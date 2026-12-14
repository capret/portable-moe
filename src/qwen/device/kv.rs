//! Optional second binding for target KV and its sparse index. Draft rings,
//! projections and recurrent layers retain the ordinary pipeline layout.
use super::*;

pub(super) fn uses_pages(name: &str) -> bool {
    matches!(
        name,
        "rope"
            | "full_attention"
            | "attention_scores"
            | "attention_scores_eight"
            | "attention_values"
            | "attention_values_eight"
            | "qsa_store"
            | "qsa_pool"
            | "qsa_score"
            | "qsa_four"
    )
}

pub(super) fn layout(device: &Device) -> (BindGroupLayout, Buffer) {
    let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Qwen target with host pages"),
        entries: &[
            binding(0, BufferBindingType::Storage { read_only: true }),
            binding(1, BufferBindingType::Storage { read_only: false }),
            binding(2, BufferBindingType::Storage { read_only: false }),
            binding(3, BufferBindingType::Uniform),
            binding(4, BufferBindingType::Storage { read_only: false }),
        ],
    });
    // Before overflow, binding 4 must be valid and distinct from the writable
    // GPU arena and the read-only placeholder used for missing weights.
    (layout, storage(device, "unused host KV", 4))
}

pub(in crate::qwen) fn page_storage(device: &Device, bytes: usize, host: bool) -> Result<Buffer> {
    let scope = device.push_error_scope(ErrorFilter::OutOfMemory);
    let buffer = if host {
        // MAP_READ requests host-cached memory on wgpu/Vulkan, just like
        // the expert banks. The device reads and writes it without mapping.
        device.create_buffer(&BufferDescriptor {
            label: Some("Qwen host-visible attention pages"),
            size: bytes as u64,
            mapped_at_creation: false,
            usage: BufferUsages::STORAGE
                | BufferUsages::COPY_SRC
                | BufferUsages::COPY_DST
                | BufferUsages::MAP_READ,
        })
    } else {
        storage(device, "Qwen GPU attention pages", bytes)
    };
    if let Some(err) = cubecl::future::block_on(scope.pop()) {
        let tier = if host { "host" } else { "GPU" };
        anyhow::bail!(
            "allocating {bytes} bytes for {tier} KV failed ({err}). Reduce context or expert slots"
        );
    }
    Ok(buffer)
}

impl DeviceGraph {
    /// Non-pooled execution reserves both tiers for every session at load.
    pub(in crate::qwen) fn attention_storage(&mut self) -> Result<Buffer> {
        let gpu = self.session_storage(
            "attention",
            self.kv_cache.attention_bytes(self.context.gpu_rows),
        )?;
        let rows = self.context.rows - self.context.gpu_rows;
        if rows > 0 {
            let bytes = self.kv_cache.attention_bytes(rows);
            let states = self
                .session_group(&gpu)
                .unwrap_or(std::slice::from_ref(&gpu))
                .to_vec();
            for state in states {
                self.host_kv
                    .insert(state, page_storage(&self.device, bytes, true)?);
            }
        }
        Ok(gpu)
    }
}
