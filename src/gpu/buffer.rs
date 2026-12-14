//! Shared storage bindings and scoped allocation errors for native graphs.
use anyhow::Result;
use wgpu::*;

pub(crate) fn binding(binding: u32, ty: BufferBindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn storage(device: &Device, label: &str, bytes: usize) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: bytes as u64,
        mapped_at_creation: false,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })
}

pub(crate) fn try_storage(dev: &Device, label: &str, bytes: usize) -> Result<Buffer> {
    let scope = dev.push_error_scope(ErrorFilter::OutOfMemory);
    let buf = storage(dev, label, bytes);
    if let Some(error) = cubecl::future::block_on(scope.pop()) {
        anyhow::bail!(
            "cannot allocate {bytes} bytes for {label}: {error}. Reduce the token budget or free GPU memory"
        );
    }
    Ok(buf)
}
