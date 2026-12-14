//! Burn tensors on the native wgpu/Vulkan backend.

pub(crate) mod buffer;
mod kernel;
mod linear;
#[cfg(windows)]
mod windows_memory;

use std::sync::OnceLock;

use burn_tensor::{Tensor, activation::silu};
use cubecl::prelude::*;
use cubecl::wgpu::{Vulkan, WgpuDevice, WgpuRuntime, WgpuSetup, init_device, init_setup};

use crate::{Error, Expert, Result};
use linear::PackedLinear;

pub type Backend = burn_wgpu::Wgpu<f32, i32, u32>;
pub type TokenTensor = Tensor<Backend, 2>;

/// Process usage and driver budget for the largest device-local Vulkan heap.
/// The budget can change when another application starts using the GPU.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct MemoryBudget {
    pub heap_bytes: u64,
    pub budget_bytes: u64,
    pub usage_bytes: u64,
    pub dedicated_used_bytes: Option<u64>,
}

impl MemoryBudget {
    /// Leave a fraction of the adapter heap for the driver, the desktop
    /// and transient graph allocations. Shared by native model families.
    pub(crate) fn reserve_mib(self) -> u32 {
        (self.heap_bytes / (8 << 20)).clamp(512, 4096) as u32
    }

    pub fn available(self) -> u64 {
        let process = self
            .budget_bytes
            .min(self.heap_bytes)
            .saturating_sub(self.usage_bytes);
        process.min(
            self.heap_bytes
                .saturating_sub(self.dedicated_used_bytes.unwrap_or(0)),
        )
    }
}

/// The Vulkan device shared by Burn tensors and packed weights in this process.
pub struct Gpu {
    pub(crate) raw_device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    device: WgpuDevice,
    client: ComputeClient<WgpuRuntime>,
    name: String,
    vendor: u32,
    adapter: wgpu::Adapter,
}

// Burn, the native graph and the memory planner must all see the same
// physical adapter. Freeze the selection at the first open, including
// when the caller chooses the default high-performance policy.
static SELECTED: OnceLock<Option<(wgpu::Instance, wgpu::Adapter)>> = OnceLock::new();

fn vulkan_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

fn enumerate(instance: &wgpu::Instance) -> Vec<wgpu::Adapter> {
    cubecl::future::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
}

/// Enumerate without opening a device or registering a CubeCL runtime.
pub fn adapters() -> Vec<wgpu::AdapterInfo> {
    enumerate(&vulkan_instance())
        .iter()
        .map(wgpu::Adapter::get_info)
        .collect()
}

/// Pin this process to one Vulkan adapter before opening its first GPU.
/// Indices come from [adapters] and can change across driver updates.
pub fn select_adapter(index: usize) -> Result<()> {
    if std::env::var_os("CUBECL_WGPU_DEFAULT_DEVICE").is_some() {
        return Err(Error::Gpu(
            "unset CUBECL_WGPU_DEFAULT_DEVICE before selecting an adapter".into(),
        ));
    }
    let instance = vulkan_instance();
    let devices = enumerate(&instance);
    let count = devices.len();
    let adapter = devices.into_iter().nth(index).ok_or_else(|| {
        Error::Gpu(format!(
            "Vulkan adapter {index} unavailable ({count} enumerated). Run portable-moe adapters"
        ))
    })?;
    SELECTED
        .set(Some((instance, adapter)))
        .map_err(|_| Error::Gpu("choose a single Vulkan adapter before opening the device".into()))
}

// CubeCL's normal setup explicitly removes MAPPABLE_PRIMARY_BUFFERS.
// Register our own device so the native graph and Burn share a queue and
// GPU routing can bind host-visible storage on adapters that expose it.
fn shared_setup(matrices: bool) -> (WgpuDevice, WgpuSetup) {
    let selected = SELECTED.get_or_init(|| None);
    if selected.is_none() && std::env::var_os("CUBECL_WGPU_DEFAULT_DEVICE").is_some() {
        let device = WgpuDevice::default();
        let setup = init_setup::<Vulkan>(&device, Default::default());
        return (device, setup);
    }
    let (instance, adapter) = selected.clone().unwrap_or_else(|| {
        let instance = vulkan_instance();
        let adapter =
            cubecl::future::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
            .expect("no Vulkan adapter");
        (instance, adapter)
    });
    let mut required_features = adapter
        .features()
        .difference(wgpu::Features::all_experimental_mask());
    let mut experimental_features = wgpu::ExperimentalFeatures::disabled();
    if matrices && supports_matrix(&adapter) {
        required_features |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        // SAFETY: opt in only for the explicit matrix mode. We accept wgpu's
        // experimental feature contract. Our built-in shader uses a checked
        // tile shape, complete subgroups and bounded workgroup arrays.
        experimental_features = unsafe { wgpu::ExperimentalFeatures::enabled() };
    }
    let (device, queue) =
        cubecl::future::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features,
            experimental_features,
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .expect("initializing shared Vulkan device");
    let setup = WgpuSetup {
        instance,
        adapter,
        device,
        queue,
        backend: wgpu::Backend::Vulkan,
    };
    (init_device(setup.clone(), Default::default()), setup)
}

fn supports_matrix(adapter: &wgpu::Adapter) -> bool {
    use wgpu::{CooperativeScalarType as T, Features as F};
    let info = adapter.get_info();
    adapter
        .features()
        .contains(F::EXPERIMENTAL_COOPERATIVE_MATRIX | F::SHADER_F16 | F::SUBGROUP)
        && matches!(info.subgroup_min_size, 32 | 64)
        && matches!(info.subgroup_max_size, 32 | 64)
        && adapter.cooperative_matrix_properties().iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                && p.ab_type == T::F16
                && p.cr_type == T::F32
                && !p.saturating_accumulation
        })
}

impl Gpu {
    pub fn open() -> &'static Self {
        Self::open_for_prefill(false)
    }
    pub(crate) fn open_for_prefill(matrices: bool) -> &'static Self {
        static GPU: OnceLock<Gpu> = OnceLock::new();
        GPU.get_or_init(|| {
            let (device, setup) = shared_setup(matrices);
            let info = setup.adapter.get_info();
            Self {
                raw_device: setup.device,
                queue: setup.queue,
                client: WgpuRuntime::client(&device),
                device,
                name: info.name,
                vendor: info.vendor,
                adapter: setup.adapter,
            }
        })
    }

    pub fn device(&self) -> &WgpuDevice {
        &self.device
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn vendor(&self) -> u32 {
        self.vendor
    }
    pub(crate) fn discrete(&self) -> bool {
        self.adapter.get_info().device_type == wgpu::DeviceType::DiscreteGpu
    }
    pub fn memory_budget(&self) -> Option<MemoryBudget> {
        use ash::vk;
        // SAFETY: borrow the exact adapter registered with wgpu. The guard
        // keeps its handles alive. We only query properties and own no handles.
        let adapter = unsafe { self.adapter.as_hal::<wgpu::hal::api::Vulkan>() }?;
        let instance = adapter.shared_instance();
        if instance.instance_api_version() < vk::API_VERSION_1_1
            || !adapter
                .physical_device_capabilities()
                .supports_extension(ash::ext::memory_budget::NAME)
        {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: Vulkan 1.1 and the budget extension were checked above.
        // The output chain lives through the synchronous query.
        unsafe {
            instance
                .raw_instance()
                .get_physical_device_memory_properties2(adapter.raw_physical_device(), &mut props);
        }
        let (i, heap) = props
            .memory_properties
            .memory_heaps_as_slice()
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, h)| h.size)?;
        #[cfg(windows)]
        let dedicated_used_bytes = windows_memory::dedicated_usage(&adapter);
        #[cfg(not(windows))]
        let dedicated_used_bytes = None;
        Some(MemoryBudget {
            heap_bytes: heap.size,
            budget_bytes: budget.heap_budget[i],
            usage_bytes: budget.heap_usage[i],
            dedicated_used_bytes,
        })
    }
    pub fn shader_f16(&self) -> bool {
        self.raw_device
            .features()
            .contains(wgpu::Features::SHADER_F16)
    }
    pub fn matrix_support(&self) -> bool {
        self.adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    }
    pub fn matrix_prefill_supported(&self) -> bool {
        supports_matrix(&self.adapter)
    }
    pub(crate) fn fixed_wave32(&self) -> bool {
        let info = self.adapter.get_info();
        info.subgroup_min_size == 32 && info.subgroup_max_size == 32
    }

    pub fn subgroup_reductions(&self) -> bool {
        let info = self.adapter.get_info();
        self.raw_device
            .features()
            .contains(wgpu::Features::SUBGROUP)
            && matches!(info.subgroup_min_size, 32 | 64)
            && matches!(info.subgroup_max_size, 32 | 64)
    }
    pub fn matrix_shapes(&self) -> Vec<wgpu::CooperativeMatrixProperties> {
        self.adapter.cooperative_matrix_properties()
    }

    pub fn synchronize(&self) -> Result<()> {
        cubecl::future::block_on(self.client.sync()).map_err(|err| Error::Gpu(err.to_string()))
    }

    /// Upload once and reuse the expert across calls to forward.
    pub fn upload(&self, expert: &Expert) -> Result<GpuExpert> {
        Ok(GpuExpert {
            gate: PackedLinear::upload(self, &expert.gate)?,
            up: PackedLinear::upload(self, &expert.up)?,
            down: PackedLinear::upload(self, &expert.down)?,
        })
    }
}

/// Burn composes the SwiGLU activation and the three packed linear projections.
pub struct GpuExpert {
    gate: PackedLinear,
    up: PackedLinear,
    down: PackedLinear,
}

impl GpuExpert {
    /// Map [tokens, model_width] to [tokens, model_width] entirely on the GPU.
    pub fn forward(&self, input: TokenTensor) -> Result<TokenTensor> {
        let gate = self.gate.forward(input.clone())?;
        let up = self.up.forward(input)?;
        self.down.forward(silu(gate) * up)
    }
}
