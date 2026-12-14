//! Portable FP32 and integer workgroups. Only the weights and their original scales
//! are resident. The host drives the dependency chain for this block check.
use crate::gpu::{
    Gpu,
    buffer::{binding, try_storage},
};
use anyhow::{Result, ensure};
use std::time::Duration;
use wgpu::*;

const MAX_VALUES: usize = 64 * 512;
const SINK_OFFSET: usize = super::WINDOW * 512 * 4;

pub struct Device {
    pub gpu: &'static Gpu,
    pub(super) dispatch_pause_ms: u16,
    layout: BindGroupLayout,
    projection: ComputePipeline,
    fixed: ComputePipeline,
    window: ComputePipeline,
    index: ComputePipeline,
    router: ComputePipeline,
    input: Buffer,
    output: Buffer,
    params: Buffer,
    readback: Buffer,
    empty: Buffer,
}

pub struct Matrix {
    data: Buffer,
    scales: Buffer,
    cols: usize,
    rows: usize,
    bits: u32,
}

impl Device {
    pub fn new() -> Result<Self> {
        let gpu = Gpu::open();
        let dev = &gpu.raw_device;
        let layout = dev.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("DeepSeek block"),
            entries: &[
                binding(0, BufferBindingType::Storage { read_only: true }),
                binding(1, BufferBindingType::Storage { read_only: true }),
                binding(2, BufferBindingType::Storage { read_only: true }),
                binding(3, BufferBindingType::Storage { read_only: false }),
                binding(4, BufferBindingType::Uniform),
            ],
        });
        let pl = dev.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = dev.create_shader_module(ShaderModuleDescriptor {
            label: Some("DeepSeek block"),
            source: ShaderSource::Wgsl(include_str!("block.wgsl").into()),
        });
        let pipeline = |entry: &str| {
            dev.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let buffer = |label: &str, size: u64, usage| {
            dev.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            gpu,
            dispatch_pause_ms: 0,
            layout,
            projection: pipeline("project"),
            fixed: pipeline("project_fixed"),
            window: pipeline("window"),
            index: pipeline("score_index"),
            router: pipeline("route"),
            input: try_storage(dev, "block input", MAX_VALUES * 4)?,
            output: try_storage(dev, "block output", MAX_VALUES * 4)?,
            params: buffer(
                "block params",
                16,
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            ),
            readback: buffer(
                "block readback",
                (MAX_VALUES * 4) as u64,
                BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            ),
            empty: try_storage(dev, "empty scale", 4)?,
        })
    }

    pub fn upload(&self, name: &str, data: &[u8]) -> Result<Buffer> {
        let dev = &self.gpu.raw_device;
        let limits = dev.limits();
        ensure!(
            !data.is_empty()
                && data.len().is_multiple_of(4)
                && (data.len() as u64)
                    <= limits
                        .max_buffer_size
                        .min(limits.max_storage_buffer_binding_size),
            "{name} does not fit a storage binding"
        );
        let buf = try_storage(dev, name, data.len())?;
        let scope = dev.push_error_scope(ErrorFilter::OutOfMemory);
        self.gpu.queue.write_buffer(&buf, 0, data);
        if let Some(err) = cubecl::future::block_on(scope.pop()) {
            anyhow::bail!("uploading {name}: {err}");
        }
        Ok(buf)
    }

    pub fn matrix(
        &self,
        name: &str,
        shape: [usize; 2],
        bits: u32,
        data: &[u8],
        scales: Option<&[u8]>,
    ) -> Result<Matrix> {
        let [rows, cols] = shape;
        let data = self.upload(name, data)?;
        let scales = match scales {
            Some(raw) => self.upload(name, raw)?,
            None => self.empty.clone(),
        };
        Ok(Matrix {
            data,
            scales,
            rows,
            cols,
            bits,
        })
    }

    fn run(
        &self,
        pipeline: &ComputePipeline,
        x: &[f32],
        buffers: [&Buffer; 2],
        args: [u32; 4],
        grid: [usize; 2],
    ) -> Result<Vec<f32>> {
        let [groups, count] = grid;
        ensure!(
            x.len() <= MAX_VALUES && count <= MAX_VALUES && groups <= 65535,
            "invalid block dimensions"
        );
        let dev = &self.gpu.raw_device;
        let queue = &self.gpu.queue;
        queue.write_buffer(&self.input, 0, bytemuck::cast_slice(x));
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&args));
        let bindings = [
            &self.input,
            buffers[0],
            buffers[1],
            &self.output,
            &self.params,
        ];
        let group = dev.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[0, 1, 2, 3, 4].map(|binding| BindGroupEntry {
                binding,
                resource: bindings[binding as usize].as_entire_binding(),
            }),
        });
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups as u32, 1, 1);
        }
        let bytes = (count * 4) as u64;
        enc.copy_buffer_to_buffer(&self.output, 0, &self.readback, 0, bytes);
        queue.submit([enc.finish()]);
        let slice = self.readback.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        dev.poll(PollType::wait_indefinitely())?;
        rx.recv()??;
        let values: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        self.readback.unmap();
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite result in DeepSeek block"
        );
        // Wait only after the queue has finished and the staging buffer
        // is unmapped. This spaces out submissions without busy-waiting.
        if self.dispatch_pause_ms != 0 {
            std::thread::sleep(Duration::from_millis(self.dispatch_pause_ms.into()));
        }
        Ok(values)
    }

    pub fn project(&self, m: &Matrix, x: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            !x.is_empty() && x.len().is_multiple_of(m.cols),
            "projection input width mismatch"
        );
        if matches!(m.bits, 4 | 8) {
            ensure!(
                m.cols <= 4 * super::WIDTH
                    && m.cols.is_multiple_of(4)
                    && x.iter().all(|v| v.is_finite() && v.to_bits() & 65535 == 0),
                "expected BF16-exact inputs for packed projection"
            );
        }
        let groups = x.len() / m.cols;
        ensure!(m.rows.is_multiple_of(groups), "invalid projection groups");
        self.run(
            if matches!(m.bits, 4 | 8) {
                &self.fixed
            } else {
                &self.projection
            },
            x,
            [&m.data, &m.scales],
            [m.cols as u32, (m.rows / groups) as u32, m.bits, 0],
            [m.rows, m.rows],
        )
    }

    #[cfg(test)]
    pub fn project_plain(&self, m: &Matrix, x: &[f32]) -> Result<Vec<f32>> {
        ensure!(x.len() == m.cols, "expected a single input vector");
        self.run(
            &self.projection,
            x,
            [&m.data, &m.scales],
            [m.cols as u32, m.rows as u32, m.bits, 0],
            [m.rows, m.rows],
        )
    }

    // Only unscaled stream-mixing and routing matrices use this path.
    // Reconstruct the signed integer before applying the shared exponent.
    pub fn project_control(&self, m: &Matrix, x: &[f32]) -> Result<Vec<f64>> {
        ensure!(
            matches!(m.bits, 16 | 32)
                && x.len() == m.cols
                && m.cols.is_multiple_of(4)
                && m.cols <= 4 * super::WIDTH
                && x.iter().all(|v| v.is_finite() && v.to_bits() & 65535 == 0),
            "expected an unscaled matrix and one BF16 input vector"
        );
        let values = self.run(
            &self.fixed,
            x,
            [&m.data, &m.scales],
            [m.cols as u32, m.rows as u32, m.bits, 1],
            [m.rows, 5 * m.rows],
        )?;
        Ok(values
            .chunks_exact(5)
            .map(|row| {
                let mantissa = row[..4].iter().fold(0i64, |n, &v| n * 65536 + v as i64);
                // Two exponent biases, 7 + 23 fraction bits, 16 alignment bits.
                mantissa as f64 * 2f64.powi(row[4] as i32 - (254 + 30 + 16))
            })
            .collect())
    }

    pub fn index_scores(&self, query: &[f32], keys: &Buffer, count: usize) -> Result<Vec<f32>> {
        ensure!(
            query.len() == 32 * 128 + 32 && count > 0 && count * 128 * 4 <= keys.size() as usize,
            "invalid index geometry"
        );
        self.run(
            &self.index,
            query,
            [keys, &self.empty],
            [0; 4],
            [count, count],
        )
    }

    // Pack the immutable sinks after the local ring, freeing one binding
    // for shared history without increasing the storage binding count.
    pub fn local_window(&self, sink: &[f32]) -> Result<Buffer> {
        ensure!(sink.len() == 64, "expected one sink per attention head");
        let buf = try_storage(
            &self.gpu.raw_device,
            "DeepSeek local KV and sinks",
            SINK_OFFSET + 64 * 4,
        )?;
        self.gpu
            .queue
            .write_buffer(&buf, SINK_OFFSET as u64, bytemuck::cast_slice(sink));
        Ok(buf)
    }

    pub fn attend(
        &self,
        q: &[f32],
        kv: &Buffer,
        count: usize,
        selection: Option<super::shared::Selection<'_>>,
    ) -> Result<Vec<f32>> {
        let (shared, compressed, offset) =
            selection.map_or((&self.empty, 0, 0), |s| (s.buffer, s.count, s.offset_words));
        ensure!(
            q.len() == MAX_VALUES
                && (1..=super::WINDOW).contains(&count)
                && compressed as usize <= super::compression::TOPK
                && kv.size() as usize == SINK_OFFSET + 64 * 4
                && (u64::from(offset) + u64::from(compressed)) * 4 <= shared.size(),
            "invalid attention window"
        );
        self.run(
            &self.window,
            q,
            [kv, shared],
            [count as u32, compressed, offset, 0],
            [64, MAX_VALUES],
        )
    }

    pub fn route(&self, logits: &[f32], bias: &Buffer) -> Result<([usize; 6], [f32; 6])> {
        ensure!(logits.len() == 384, "expected all 384 router logits");
        // Logits already reside on the host. Use exactly the same FP32
        // scores for biased GPU ranking and unbiased normalization.
        let scores: [f32; 384] = std::array::from_fn(|i| super::math::routing_score(logits[i]));
        let r = self.run(&self.router, &scores, [bias, &self.empty], [0; 4], [1, 6])?;
        let ids: [usize; 6] = std::array::from_fn(|i| r[i] as usize);
        ensure!(
            ids.iter()
                .enumerate()
                .all(|(i, id)| *id < 384 && !ids[..i].contains(id)),
            "invalid DeepSeek routing result"
        );
        let weights = super::math::routing_weights(ids.map(|i| scores[i]));
        ensure!(
            (weights.iter().sum::<f32>() - 1.5).abs() < 1e-5,
            "invalid DeepSeek routing weights"
        );
        Ok((ids, weights))
    }
}
