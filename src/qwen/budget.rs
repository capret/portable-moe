//! Allocate expert pools only once all fixed model allocations are present.
#[cfg(test)]
use super::EXPERT_BYTES;
use super::{CacheLayout, DEFAULT_SLOTS, EXPERTS, LAYERS, device, layout::Placement};
use crate::gpu::{Gpu, MemoryBudget};
use anyhow::{Context, Result, ensure};
use wgpu::{Buffer, PollType};

const MIB: u64 = 1 << 20;
#[cfg(test)]
const STEP: u64 = (LAYERS * EXPERT_BYTES) as u64;
pub(super) const PAD: u64 = 128 * MIB;
pub(super) const DEFAULT_RESERVE: u32 = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SlotCount {
    Fixed(usize),
    Auto,
    /// Scale the reserve with the adapter, then rebalance between requests.
    #[default]
    Adaptive,
}

impl serde::Serialize for SlotCount {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Adaptive => serializer.serialize_str("adaptive"),
            Self::Fixed(n) => serializer.serialize_u64(*n as u64),
        }
    }
}

impl std::str::FromStr for SlotCount {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        if value == "adaptive" {
            return Ok(Self::Adaptive);
        }
        if value == "auto" {
            return Ok(Self::Auto);
        }
        Ok(Self::Fixed(
            value
                .parse()
                .context("expected --slots adaptive, auto or 8..256")?,
        ))
    }
}

impl SlotCount {
    /// Auto keeps at least the original 64-slot verification budget.
    pub fn minimum(self) -> usize {
        match self {
            Self::Fixed(n) => n,
            Self::Auto | Self::Adaptive => DEFAULT_SLOTS,
        }
    }

    pub fn automatic(self) -> bool {
        !matches!(self, Self::Fixed(_))
    }

    pub(super) fn reserve(self, explicit: Option<u32>, budget: Option<MemoryBudget>) -> u32 {
        explicit.unwrap_or_else(|| match (self, budget) {
            (Self::Adaptive, Some(b)) => (b.heap_bytes / (8 * MIB)).clamp(512, 4096) as u32,
            _ => DEFAULT_RESERVE,
        })
    }

    pub fn validate(self, layout: CacheLayout, reserve: Option<u32>) -> Result<()> {
        layout.capacities(self.minimum())?;
        if let Some(mib) = reserve {
            ensure!(
                self.automatic(),
                "--vram-reserve-mib requires --slots auto or adaptive"
            );
            ensure!(mib >= 512, "leave at least 512 MiB for runtime allocations");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct CachePlan {
    pub slots_per_layer: usize,
    pub total_slots: usize,
    pub pool_bytes: u64,
    pub resident_layers: usize,
    pub host_bank_bytes: u64,
    pub expert_host_mib: Option<u32>,
    pub stream_cache_bytes: u64,
    pub gpu_route_layers: usize,
    pub adaptive: bool,
    pub reserve_mib: Option<u32>,
    pub initial_slots_per_layer: usize,
    pub retries: usize,
    pub before: Option<MemoryBudget>,
    pub after: Option<MemoryBudget>,
    pub headroom_bytes: Option<u64>,
}

fn choose(available: u64, reserve: u64, limit: usize, placement: Placement) -> Result<usize> {
    let usable = available.saturating_sub(reserve + PAD);
    // Tiered placement may change which layers are pinned. Check the
    // actual per-layer byte total and each binding for every candidate.
    for slots in (DEFAULT_SLOTS..=EXPERTS).rev() {
        let caps = placement.capacities(slots)?;
        if placement.widths.pool_bytes(&caps) <= usable
            && caps
                .iter()
                .zip(placement.widths.0)
                .all(|(cap, stride)| cap * stride <= limit)
        {
            return Ok(slots);
        }
    }
    anyhow::bail!(
        "cannot fit the minimum auto cache ({} MiB) with {} MiB reserve and {} MiB padding. Available {} MiB, binding limit {} MiB. Free GPU memory or use a smaller fixed uniform cache",
        placement
            .widths
            .pool_bytes(&placement.capacities(DEFAULT_SLOTS)?)
            / MIB,
        reserve / MIB,
        PAD / MIB,
        available / MIB,
        limit as u64 / MIB
    )
}

/// An optimistic hint only. The normal allocation probe still touches all
/// pools and rechecks headroom. If it backs off, the loader builds any
/// missing banks from the actual capacities after that probe.
pub(super) fn defer_banks(
    request: SlotCount,
    discrete: bool,
    budget: Option<MemoryBudget>,
    reserve_mib: Option<u32>,
    future: u64,
    resident_bytes: u64,
) -> bool {
    discrete
        && request.automatic()
        && budget.is_some_and(|sample| {
            let reserve = u64::from(request.reserve(reserve_mib, budget)) * MIB;
            sample.available().saturating_sub(future) >= reserve + PAD + resident_bytes
        })
}

fn smaller(current: usize, deficit: u64, step: u64) -> Result<usize> {
    ensure!(
        current > DEFAULT_SLOTS,
        "insufficient VRAM at the minimum auto cache. Free GPU memory or use a smaller fixed uniform cache"
    );
    let reduction = (deficit + PAD).div_ceil(step) as usize;
    Ok(current.saturating_sub(reduction.max(8)).max(DEFAULT_SLOTS))
}

fn snapshot(gpu: &Gpu, auto: bool) -> Result<Option<MemoryBudget>> {
    let b = gpu.memory_budget();
    if auto {
        let sample = b.context(
            "--slots auto or adaptive requires VK_EXT_memory_budget. Use fixed --slots instead",
        )?;
        if cfg!(windows) {
            ensure!(
                sample.dedicated_used_bytes.is_some(),
                "Windows dedicated VRAM counter unavailable. Use fixed --slots or enable GPU performance counters"
            );
        }
    }
    Ok(b)
}

// OS counters may lag a submission. Charge at least the pool payload
// and any larger increase already visible in process-local allocations.
fn headroom(before: MemoryBudget, after: MemoryBudget, bytes: u64) -> u64 {
    let growth = after.usage_bytes.saturating_sub(before.usage_bytes);
    after
        .available()
        .min(before.available().saturating_sub(bytes.max(growth)))
}

pub(super) fn allocate(
    gpu: &Gpu,
    placement: Placement,
    request: SlotCount,
    reserve_mib: Option<u32>,
    future_bytes: u64,
) -> Result<(CachePlan, Vec<Buffer>)> {
    allocate_with_probe(
        gpu,
        placement,
        request,
        reserve_mib,
        || {
            // Preserve the raw memory samples for diagnostics. Account for the
            // unbacked KV pages in the spending limit instead.
            snapshot(gpu, request == SlotCount::Auto)
        },
        future_bytes,
    )
}

fn allocate_with_probe(
    gpu: &Gpu,
    placement: Placement,
    request: SlotCount,
    reserve_mib: Option<u32>,
    mut probe: impl FnMut() -> Result<Option<MemoryBudget>>,
    future_bytes: u64,
) -> Result<(CachePlan, Vec<Buffer>)> {
    let device = &gpu.raw_device;
    let limits = device.limits();
    let limit = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size) as usize;
    let auto = request.automatic();
    gpu.queue.submit([]);
    device.poll(PollType::wait_indefinitely())?;
    let before = probe()?;
    // Adaptive can still run at the conservative floor without budget counters.
    // Explicit reserves must remain verifiable.
    let fallback = request == SlotCount::Adaptive && before.is_none() && reserve_mib.is_none();
    let reserve_mib = auto.then(|| request.reserve(reserve_mib, before));
    let reserve = u64::from(reserve_mib.unwrap_or(0)) * MIB + future_bytes;
    let initial = match request {
        SlotCount::Fixed(slots) => slots,
        SlotCount::Adaptive if fallback => DEFAULT_SLOTS,
        SlotCount::Auto | SlotCount::Adaptive => choose(
            before.context("missing VRAM budget")?.available(),
            reserve,
            limit,
            placement,
        )?,
    };
    let mut slots = initial;
    let mut retries = 0;
    loop {
        let capacities = placement.capacities(slots)?;
        ensure!(
            capacities
                .iter()
                .zip(placement.widths.0)
                .all(|(c, stride)| c * stride <= limit),
            "expert pool exceeds device limit"
        );
        let mut pools = Vec::with_capacity(LAYERS);
        let mut pressure = None;
        for (capacity, stride) in capacities.into_iter().zip(placement.widths.0) {
            let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let pool = device::storage(device, "expert slots", capacity * stride);
            if let Some(err) = cubecl::future::block_on(scope.pop()) {
                ensure!(
                    auto,
                    "allocating fixed expert cache failed ({err}). Reduce --slots"
                );
                pressure = Some(0);
                break;
            }
            pools.push(pool);
        }
        if pressure.is_none() {
            // Touch the entire pool before measuring again. A successful
            // lazy allocation alone does not establish physical residency.
            let mut encoder = device.create_command_encoder(&Default::default());
            for pool in &pools {
                encoder.clear_buffer(pool, 0, None);
            }
            gpu.queue.submit([encoder.finish()]);
            device.poll(PollType::wait_indefinitely())?;
            let after = probe()?;
            let pool_bytes = placement.widths.pool_bytes(&capacities);
            let headroom_bytes = before.zip(after).map(|(b, a)| headroom(b, a, pool_bytes));
            let deficit = if auto && !fallback {
                reserve.saturating_sub(headroom_bytes.context("lost VRAM budget")?)
            } else {
                0
            };
            if deficit > 0 {
                pressure = Some(deficit);
            } else {
                return Ok((
                    CachePlan {
                        slots_per_layer: slots,
                        total_slots: slots * LAYERS,
                        pool_bytes,
                        resident_layers: 0,
                        host_bank_bytes: 0,
                        gpu_route_layers: 0,
                        expert_host_mib: None,
                        stream_cache_bytes: 0,
                        adaptive: request == SlotCount::Adaptive,
                        reserve_mib,
                        initial_slots_per_layer: initial,
                        retries,
                        before,
                        after,
                        headroom_bytes,
                    },
                    pools,
                ));
            }
        }
        // No layer references a trial pool. Release every allocation before
        // retrying, including after a failure partway through the 40 layers.
        drop(pools);
        device.poll(PollType::wait_indefinitely())?;
        slots = smaller(
            slots,
            pressure.unwrap(),
            placement.widths.pool_bytes(&[1; LAYERS]),
        )?;
        let free = probe()?.context("lost VRAM budget")?.available();
        slots = slots.min(choose(free, reserve, limit, placement)?);
        retries += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn automatic_sizing_uses_actual_formats_and_device_limits() -> Result<()> {
        let mut widths = super::super::tiers::Widths::default();
        for (i, width) in widths.0.iter_mut().enumerate() {
            *width = 4096 * (84 + 84 + if i % 2 == 0 { 84 } else { 110 });
        }
        let layout = Placement::new(CacheLayout::Uniform, 0, None).with_widths(widths);
        let reserve = 1024 * MIB;
        let free = widths.pool_bytes(&[100; LAYERS]) + reserve + PAD;
        assert_eq!(choose(free, reserve, 256 * EXPERT_BYTES, layout)?, 100);
        assert_eq!(choose(free - 1, reserve, 256 * EXPERT_BYTES, layout)?, 99);
        assert_eq!(choose(free, reserve, 80 * widths.0[1], layout)?, 80);
        assert!(choose(free, reserve, 64 * widths.0[1] - 1, layout).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires an idle Vulkan GPU with at least 5 GiB free"]
    fn retry_replaces_all_trial_pools() -> Result<()> {
        let gpu = Gpu::open();
        // Allocate real buffers and simulate competing usage only at the
        // first post-allocation check. Never deliberately exhaust the GPU.
        let mut checks = 0;
        let (plan, pools) = allocate_with_probe(
            gpu,
            Placement::new(CacheLayout::Profiled, LAYERS, None),
            SlotCount::Auto,
            None,
            || {
                let mut b = snapshot(gpu, true)?.unwrap();
                checks += 1;
                let free = match checks {
                    1 => 72 * STEP + 1024 * MIB + PAD,
                    2 => 900 * MIB,
                    _ => return Ok(Some(b)),
                };
                ensure!(
                    b.available() >= free,
                    "insufficient free memory for the test"
                );
                b.budget_bytes = b.usage_bytes + free;
                Ok(Some(b))
            },
            0,
        )?;
        assert_eq!(
            (checks, plan.retries, plan.initial_slots_per_layer),
            (4, 1, 72)
        );
        assert_eq!(plan.slots_per_layer, 64);
        assert_eq!(pools.len(), LAYERS);
        for (pool, cap) in pools.iter().zip(CacheLayout::Profiled.capacities(64)?) {
            assert_eq!(pool.size(), (cap * EXPERT_BYTES) as u64);
        }
        Ok(())
    }
    #[test]
    fn bank_deferral_requires_room_for_the_entire_model() {
        let future = 500 * MIB;
        let budget = Some(MemoryBudget {
            heap_bytes: 32 * 1024 * MIB,
            usage_bytes: 0,
            dedicated_used_bytes: None,
            budget_bytes: STEP * EXPERTS as u64 + 4096 * MIB + PAD + future,
        });
        let adaptive = SlotCount::Adaptive;
        assert!(defer_banks(
            adaptive,
            true,
            budget,
            None,
            future,
            STEP * EXPERTS as u64
        ));
        assert!(!defer_banks(
            adaptive,
            true,
            budget,
            None,
            future + 1,
            STEP * EXPERTS as u64
        ));
        assert!(!defer_banks(
            adaptive,
            false,
            budget,
            None,
            0,
            STEP * EXPERTS as u64
        ));
        assert!(!defer_banks(
            adaptive,
            true,
            None,
            None,
            0,
            STEP * EXPERTS as u64
        ));
        assert!(!defer_banks(
            SlotCount::Fixed(64),
            true,
            budget,
            None,
            0,
            STEP * EXPERTS as u64
        ));
        assert!(!defer_banks(
            SlotCount::Auto,
            true,
            budget,
            Some(4800),
            future,
            STEP * EXPERTS as u64
        ));
    }

    #[test]
    fn respects_global_usage_and_process_budget() {
        let mut sample = MemoryBudget {
            heap_bytes: 16 * 1024 * MIB,
            budget_bytes: 14 * 1024 * MIB,
            usage_bytes: 4 * 1024 * MIB,
            dedicated_used_bytes: Some(9 * 1024 * MIB),
        };
        assert_eq!(sample.available(), 7 * 1024 * MIB);
        assert_eq!(headroom(sample, sample, 1024 * MIB), 6 * 1024 * MIB);
        let grown = MemoryBudget {
            usage_bytes: sample.usage_bytes + 1280 * MIB,
            ..sample
        };
        assert_eq!(headroom(sample, grown, 1024 * MIB), (7 * 1024 - 1280) * MIB);
        sample.dedicated_used_bytes = None;
        assert_eq!(sample.available(), 10 * 1024 * MIB);
        sample.usage_bytes = sample.heap_bytes;
        assert_eq!(sample.available(), 0);
    }
    #[test]
    fn reserves_headroom_and_checks_largest_binding() {
        let reserve = 1024 * MIB;
        let free = 160 * STEP + reserve + PAD;
        let layout = Placement::new(CacheLayout::Profiled, LAYERS, None);
        assert_eq!(
            choose(free, reserve, 256 * EXPERT_BYTES, layout).unwrap(),
            160
        );
        assert_eq!(
            choose(free - 1, reserve, 256 * EXPERT_BYTES, layout).unwrap(),
            159
        );
        assert!(choose(free, reserve, 103 * EXPERT_BYTES, layout).is_err());
        assert!(choose(free, reserve, 128 * EXPERT_BYTES, layout).unwrap() < 128);
        assert_eq!(
            choose(
                free,
                reserve,
                128 * EXPERT_BYTES,
                Placement::new(CacheLayout::Uniform, LAYERS, None)
            )
            .unwrap(),
            128
        );
        assert!(
            choose(
                64 * STEP + reserve + PAD - 1,
                reserve,
                256 * EXPERT_BYTES,
                layout
            )
            .is_err()
        );
        assert_eq!(
            choose(512 * STEP, reserve, 256 * EXPERT_BYTES, layout).unwrap(),
            256
        );
    }
    #[test]
    fn adaptive_reserve_scales_with_the_heap() {
        let mode = "adaptive".parse::<SlotCount>().unwrap();
        for (gib, expected) in [(2, 512), (8, 1024), (16, 2048), (24, 3072), (64, 4096)] {
            let budget = Some(MemoryBudget {
                heap_bytes: gib << 30,
                budget_bytes: 0,
                usage_bytes: 0,
                dedicated_used_bytes: None,
            });
            assert_eq!(mode.reserve(None, budget), expected);
            assert_eq!(mode.reserve(Some(1600), budget), 1600);
            assert_eq!(SlotCount::Auto.reserve(None, budget), 1024);
        }
    }
    #[test]
    fn pressure_retries_decrease_to_a_bounded_floor() {
        assert_eq!(smaller(160, 0, STEP).unwrap(), 152);
        assert!(smaller(160, 16 * STEP, STEP).unwrap() < 144);
        assert_eq!(smaller(68, 0, STEP).unwrap(), 64);
        assert!(smaller(64, 0, STEP).is_err());
        assert_eq!("auto".parse::<SlotCount>().unwrap(), SlotCount::Auto);
        assert!(
            SlotCount::Auto
                .validate(CacheLayout::Profiled, Some(511))
                .is_err()
        );
        assert!(
            SlotCount::Fixed(64)
                .validate(CacheLayout::Uniform, Some(1024))
                .is_err()
        );
    }
}
