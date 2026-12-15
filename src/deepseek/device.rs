//! Portable FP32 and integer workgroups for DeepSeek replay and decoding.
//! Queue ordering keeps dependent projections and stream updates on device.
mod cache;
mod chunks;
mod experts;
mod transform;
use crate::gpu::{
    Gpu,
    buffer::{binding, try_storage},
};
use anyhow::{Result, ensure};
pub(super) use cache::{Cache as WeightCache, Key, WeightStats};
pub(super) use chunks::Packed;
pub(super) use experts::{EXPERT_BYTES, Part};
pub(super) use transform::RoutedInput;

use std::{
    cell::{Cell, OnceCell, RefCell},
    time::Duration,
};
use wgpu::*;

fn carries_streams(layer: usize) -> bool {
    (1..super::BLOCKS).contains(&layer) && super::engram::layout(layer).is_none()
}

// The largest incremental weight chunk is 10 MiB (1,024 BF16 head rows).
pub(super) const CHUNK: usize = 1024;

const SHADER: &str = concat!(
    include_str!("block.wgsl"),
    "\n",
    include_str!("transform.wgsl"),
    "\n",
    include_str!("expert_fp4.wgsl")
);
const MAX_VALUES: usize = 64 * 512;
const SINK_OFFSET: usize = super::WINDOW * 512 * 4;

struct Dispatch<'a> {
    buffers: [&'a Buffer; 2],
    groups: usize,
    count: usize,
}

#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct Work {
    pub dispatches: u64,
    pub submissions: u64,
    pub host_waits: u64,
    pub readbacks: u64,
    pub readback_bytes: u64,
    pub peak_batch_dispatches: usize,
    pub peak_projection_terms: usize,
    pub staging_bytes: u64,
    pub staging_reuses: u64,
}

pub struct Device {
    pub gpu: &'static Gpu,
    pub(super) dispatch_pause_ms: u16,
    pub(super) work: Cell<Work>,
    pub(super) weights: RefCell<WeightCache<Matrix>>,
    // Only ephemeral projection chunks may use these slots. Each job
    // in an encoder owns a distinct pair until the queue submission.
    staging: RefCell<Vec<[Option<Buffer>; 2]>>,
    belt: RefCell<wgpu::util::StagingBelt>,
    copies: RefCell<Option<CommandEncoder>>,
    layout: BindGroupLayout,
    projection: ComputePipeline,
    fixed: ComputePipeline,
    expert_fp4: ComputePipeline,
    window: ComputePipeline,
    index: ComputePipeline,
    router: ComputePipeline,
    activate: ComputePipeline,
    expert_input: ComputePipeline,
    normalize: ComputePipeline,
    transform: ComputePipeline,
    vectors: OnceCell<transform::Vectors>,
    experts: OnceCell<experts::Scratch>,
    input: Buffer,
    output: Buffer,
    params: Buffer,
    readback: Buffer,
    empty: Buffer,
}

#[derive(Clone)]
pub struct Matrix {
    pub(super) data: Buffer,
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
            source: ShaderSource::Wgsl(SHADER.into()),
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
            work: Cell::default(),
            weights: RefCell::new(WeightCache::new(None, None, false, false)),
            staging: RefCell::default(),
            belt: RefCell::new(wgpu::util::StagingBelt::new(dev.clone(), 8 << 20)),
            copies: RefCell::default(),
            layout,
            projection: pipeline("project"),
            fixed: pipeline("project_fixed"),
            expert_fp4: pipeline("expert_fp4"),
            window: pipeline("window"),
            index: pipeline("score_index"),
            router: pipeline("route"),
            activate: pipeline("expert_activation"),
            expert_input: pipeline("expert_input"),
            normalize: pipeline("normalize_stream"),
            transform: pipeline("transform_heads"),
            vectors: OnceCell::new(),
            experts: OnceCell::new(),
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

    pub(super) fn weight(&self, key: Key, data: &[u8], scales: Option<&[u8]>) -> Result<Matrix> {
        let bytes = (data.len() + scales.map_or(0, <[u8]>::len)) as u64;
        let shape = key.shape;
        let bits = key.bits;
        self.weights.borrow_mut().get_or_upload(key, bytes, |_, _| {
            self.matrix("DeepSeek weight", shape, bits, data, scales)
        })
    }

    // Refill a slot only after submitting the previous batch. All transfer
    // commands precede the batch's compute commands on the same queue.
    // Cached matrices must never alias a streaming slot.
    fn projection_weight(&self, chunk: chunks::Chunk<'_>, job: usize) -> Result<Matrix> {
        let chunks::Chunk { key, data, scales } = chunk;
        let bytes = (data.len() + scales.map_or(0, <[u8]>::len)) as u64;
        let [rows, cols] = key.shape;
        let bits = key.bits;
        self.weights
            .borrow_mut()
            .get_or_upload(key, bytes, |retain, recycled| {
                debug_assert!(recycled.is_none());
                if retain {
                    return self.matrix("DeepSeek weight", [rows, cols], bits, data, scales);
                }
                ensure!(job < 8, "too many streamed projections in a batch");
                let mut slots = self.staging.borrow_mut();
                if slots.len() <= job {
                    slots.resize_with(job + 1, Default::default);
                }
                let [values, factors] = &mut slots[job];
                let data = self.stage(values, data)?;
                let scales = match scales {
                    Some(raw) => self.stage(factors, raw)?,
                    None => self.empty.clone(),
                };
                Ok(Matrix {
                    data,
                    scales,
                    rows,
                    cols,
                    bits,
                })
            })
    }

    fn streaming_slot(&self, slot: &mut Option<Buffer>, size: usize) -> Result<Buffer> {
        ensure!(
            size > 0 && size.is_multiple_of(4),
            "invalid streamed weight size"
        );
        let mut work = self.work.get();
        let buf = if let Some(buf) = slot.as_ref().filter(|b| b.size() >= size as u64) {
            work.staging_reuses += 1;
            buf.clone()
        } else {
            let buf = try_storage(&self.gpu.raw_device, "DeepSeek streamed weight", size)?;
            work.staging_bytes += buf.size() - slot.as_ref().map_or(0, Buffer::size);
            *slot = Some(buf.clone());
            buf
        };
        self.work.set(work);
        Ok(buf)
    }

    fn stage(&self, slot: &mut Option<Buffer>, data: &[u8]) -> Result<Buffer> {
        let buf = self.streaming_slot(slot, data.len())?;
        let mut copies = self.copies.borrow_mut();
        let encoder = copies.get_or_insert_with(|| {
            self.gpu
                .raw_device
                .create_command_encoder(&Default::default())
        });
        let mut view = self.belt.borrow_mut().write_buffer(
            encoder,
            &buf,
            0,
            BufferSize::new(data.len() as u64).unwrap(),
        );
        view.slice(..).copy_from_slice(data);
        Ok(buf)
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
        self.run_batch(
            pipeline,
            x,
            args,
            &[Dispatch {
                buffers,
                groups,
                count,
            }],
            (0, true),
        )
    }

    // Several consecutive batches can accumulate independent chunks
    // in readback before the final map. Only the first needs to upload x.
    fn run_batch(
        &self,
        pipeline: &ComputePipeline,
        x: &[f32],
        args: [u32; 4],
        jobs: &[Dispatch<'_>],
        (pending, flush): (usize, bool),
    ) -> Result<Vec<f32>> {
        let count: usize = jobs.iter().map(|job| job.count).sum();
        ensure!(
            x.len() <= MAX_VALUES
                && count > 0
                && pending + count <= MAX_VALUES
                && jobs
                    .iter()
                    .all(|j| (1..=65535).contains(&j.groups) && j.count > 0),
            "invalid block dimensions"
        );
        let dev = &self.gpu.raw_device;
        let queue = &self.gpu.queue;
        if pending == 0 {
            queue.write_buffer(&self.input, 0, bytemuck::cast_slice(x));
        }
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&args));
        let mut enc = dev.create_command_encoder(&Default::default());
        let mut bytes = (pending * 4) as u64;
        for job in jobs {
            let bindings = [
                &self.input,
                job.buffers[0],
                job.buffers[1],
                &self.output,
                &self.params,
            ];
            self.encode(&mut enc, pipeline, bindings, job.groups);
            let size = (job.count * 4) as u64;
            enc.copy_buffer_to_buffer(&self.output, 0, &self.readback, bytes, size);
            bytes += size;
        }
        self.submit(enc, jobs.len(), if flush { bytes } else { 0 })
    }

    fn encode(
        &self,
        enc: &mut CommandEncoder,
        pipeline: &ComputePipeline,
        bindings: [&Buffer; 5],
        groups: usize,
    ) {
        let dev = &self.gpu.raw_device;
        let group = dev.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[0, 1, 2, 3, 4].map(|binding| BindGroupEntry {
                binding,
                resource: bindings[binding as usize].as_entire_binding(),
            }),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups as u32, 1, 1);
        }
    }

    // A zero-byte submission leaves intermediates on the device. Queue
    // ordering handles dependencies. Pacing still drains every batch
    // before sleeping, even if there is no mapped output.
    fn submit(&self, enc: CommandEncoder, dispatches: usize, bytes: u64) -> Result<Vec<f32>> {
        if let Some(copies) = self.copies.borrow_mut().take() {
            let mut belt = self.belt.borrow_mut();
            belt.finish();
            self.gpu.queue.submit([copies.finish(), enc.finish()]);
            belt.recall();
        } else {
            self.gpu.queue.submit([enc.finish()]);
        }
        let dev = &self.gpu.raw_device;
        let values = if bytes != 0 {
            let slice = self.readback.slice(..bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            dev.poll(PollType::wait_indefinitely())?;
            rx.recv()??;
            let values: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
            self.readback.unmap();
            values
        } else {
            if self.dispatch_pause_ms != 0 {
                dev.poll(PollType::wait_indefinitely())?;
            }
            Vec::new()
        };
        let mut work = self.work.get();
        work.dispatches += dispatches as u64;
        work.submissions += 1;
        work.host_waits += u64::from(bytes != 0 || self.dispatch_pause_ms != 0);
        work.readbacks += u64::from(bytes != 0);
        work.readback_bytes += bytes;
        work.peak_batch_dispatches = work.peak_batch_dispatches.max(dispatches);
        self.work.set(work);
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite result in DeepSeek block"
        );
        // Wait only after the queue has finished and the staging buffer
        // is unmapped. This spaces out submissions without busy-waiting.
        if self.dispatch_pause_ms != 0 {
            std::thread::sleep(Duration::from_millis(
                u64::from(self.dispatch_pause_ms) * dispatches as u64,
            ));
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

    // Unscaled matrices can return a wide accumulator.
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
        Ok(Self::wide_products(&values))
    }

    fn wide_products(values: &[f32]) -> Vec<f64> {
        values
            .chunks_exact(5)
            .map(|row| {
                let mantissa = row[..4].iter().fold(0i64, |n, &v| n * 65536 + v as i64);
                // Two exponent biases, 7 + 23 fraction bits, 16 alignment bits.
                mantissa as f64 * 2f64.powi(row[4] as i32 - (254 + 30 + 16))
            })
            .collect()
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
        seen: usize,
        selection: Option<super::shared::Selection<'_>>,
    ) -> Result<Vec<f32>> {
        let (count, first) = window_layout(seen);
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
            [count as u32, compressed, offset, first as u32],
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

fn window_layout(seen: usize) -> (usize, usize) {
    let count = seen.min(super::WINDOW);
    (count, (seen - count) % super::WINDOW)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn shader_is_valid_without_an_adapter() {
        let source = SHADER;
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }

    #[test]
    fn logical_rows_follow_the_cpu_window_after_wrap() {
        use crate::deepseek::{MAX_REPLAY, WINDOW};
        let mut slots = [0; WINDOW];
        for pos in 0..MAX_REPLAY {
            slots[pos % WINDOW] = pos;
            let (count, first) = window_layout(pos + 1);
            let actual = (0..count).map(|i| slots[(i + first) % WINDOW]);
            assert!(actual.eq((pos + 1).saturating_sub(WINDOW)..=pos));
        }
    }
}
