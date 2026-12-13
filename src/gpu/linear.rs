use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use burn_tensor::{DType, TensorPrimitive};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

use super::{Gpu, TokenTensor, kernel};
use crate::{Error, Q4Matrix, Result};

struct PackedLinearBuffer {
    handle: Handle,
    elements: usize,
}

impl PackedLinearBuffer {
    fn upload(gpu: &Gpu, bytes: &[u8]) -> Result<Self> {
        if bytes.len() as u64 > gpu.client.properties().memory.max_page_size {
            return Err(Error::Shape(
                "packed weights exceed the adapter binding limit",
            ));
        }
        Ok(Self {
            handle: gpu.client.create_from_slice(bytes),
            elements: bytes.len() / 4,
        })
    }

    fn arg(&self) -> ArrayArg<WgpuRuntime> {
        // SAFETY: both weight words and scales have four bytes per element.
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), self.elements) }
    }
}

pub(super) struct PackedLinear {
    words: PackedLinearBuffer,
    scales: PackedLinearBuffer,
    device: WgpuDevice,
    rows: usize,
    columns: usize,
}

impl PackedLinear {
    pub(super) fn upload(gpu: &Gpu, matrix: &Q4Matrix) -> Result<Self> {
        let max_rows = gpu.client.properties().hardware.max_cube_count.0 as usize;
        if matrix.rows > max_rows || matrix.cols > u32::MAX as usize {
            return Err(Error::Shape("weight dimensions exceed GPU indexing limits"));
        }
        Ok(Self {
            words: PackedLinearBuffer::upload(gpu, u32::as_bytes(&matrix.words))?,
            scales: PackedLinearBuffer::upload(gpu, f32::as_bytes(&matrix.scales))?,
            device: gpu.device.clone(),
            rows: matrix.rows,
            columns: matrix.cols,
        })
    }

    pub(super) fn forward(&self, input: TokenTensor) -> Result<TokenTensor> {
        let [tokens, width] = input.dims();
        if tokens == 0
            || width != self.columns
            || input.device() != self.device
            || input.dtype() != DType::F32
        {
            return Err(Error::Shape(
                "expected nonempty FP32 tokens of the expert width on its device",
            ));
        }
        let input = into_contiguous(input.into_primitive().tensor());
        let client = input.client.clone();
        let props = client.properties();
        let tile = if tokens == 1 { 1 } else { 4 };
        let groups = tokens.div_ceil(tile);
        let elements = tokens
            .checked_mul(self.rows)
            .ok_or(Error::Shape("output size overflow"))?;
        let bytes = elements
            .checked_mul(4)
            .ok_or(Error::Shape("output byte size overflow"))?;
        if groups > props.hardware.max_cube_count.1 as usize
            || bytes as u64 > props.memory.max_page_size
            || elements > u32::MAX as usize
            || tokens.saturating_mul(width) > u32::MAX as usize
        {
            return Err(Error::Shape("batch exceeds GPU dispatch or binding limits"));
        }
        let output = CubeTensor::new_contiguous(
            client.clone(),
            self.device.clone(),
            [tokens, self.rows].into(),
            client.empty(bytes),
            DType::F32,
        );
        kernel::project_q4::launch(
            &client,
            CubeCount::Static(self.rows as u32, groups as u32, 1),
            CubeDim::new_2d(kernel::LANES as u32, tile as u32),
            self.words.arg(),
            self.scales.arg(),
            input.into_array_arg(),
            output.clone().into_array_arg(),
            self.columns,
            self.rows,
            tile,
        );
        Ok(TokenTensor::from_primitive(TensorPrimitive::Float(output)))
    }
}
