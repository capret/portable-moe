//! Compile once and replay one causal token per command buffer. Large
//! matrices are split on complete rows to fit the adapter's binding limit.
use super::super::device::{binding, storage};
use super::plan::*;
use crate::gpu::Gpu;
use anyhow::{Result, ensure};
use std::collections::HashMap;
use wgpu::{util::DeviceExt, *};

struct Dispatch {
    pipeline: ComputePipeline,
    group: BindGroup,
    rows: u32,
}

struct Compiler<'a> {
    gpu: &'a Gpu,
    scratch: Buffer,
    empty: Buffer,
    layout: BindGroupLayout,
    pipeline_layout: PipelineLayout,
    module: ShaderModule,
    pipelines: HashMap<(&'static str, u32), ComputePipeline>,
}

fn try_storage(dev: &Device, label: &str, bytes: usize) -> Result<Buffer> {
    let scope = dev.push_error_scope(ErrorFilter::OutOfMemory);
    let buf = storage(dev, label, bytes);
    if let Some(error) = cubecl::future::block_on(scope.pop()) {
        anyhow::bail!(
            "cannot allocate {bytes} bytes for {label}: {error}. Reduce the token budget or free GPU memory"
        );
    }
    Ok(buf)
}

fn tile_rows(limit: u64, max_groups: u32, row_bytes: usize) -> Result<usize> {
    let n = (limit / row_bytes as u64).min(u64::from(max_groups));
    ensure!(n > 0, "matrix row exceeds device limits");
    Ok(n as usize)
}

impl<'a> Compiler<'a> {
    fn new(gpu: &'a Gpu) -> Self {
        let dev = &gpu.raw_device;
        let layout = dev.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("dense token"),
            entries: &[
                binding(0, BufferBindingType::Storage { read_only: true }),
                binding(1, BufferBindingType::Storage { read_only: false }),
                binding(2, BufferBindingType::Storage { read_only: false }),
                binding(3, BufferBindingType::Uniform),
            ],
        });
        let pipeline_layout = dev.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = dev.create_shader_module(ShaderModuleDescriptor {
            label: Some("dense Qwen"),
            source: ShaderSource::Wgsl(shader().into()),
        });
        Self {
            gpu,
            layout,
            pipeline_layout,
            module,
            pipelines: HashMap::new(),
            scratch: storage(dev, "dense token", (RESULT + 1) * 4),
            empty: storage(dev, "unused", 4),
        }
    }

    fn compile(&mut self, ops: &[Op<'_>], state: &Buffer, out: &mut Vec<Dispatch>) -> Result<()> {
        let dev = &self.gpu.raw_device;
        let limits = dev.limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        for op in ops {
            let pipeline = self
                .pipelines
                .entry((op.entry, op.kind))
                .or_insert_with(|| {
                    dev.create_compute_pipeline(&ComputePipelineDescriptor {
                        label: Some(op.entry),
                        layout: Some(&self.pipeline_layout),
                        module: &self.module,
                        entry_point: Some(op.entry),
                        cache: None,
                        compilation_options: PipelineCompilationOptions {
                            constants: &[("kind", f64::from(op.kind))],
                            ..Default::default()
                        },
                    })
                });
            let matrix = op.entry == "project";
            let stride = if matrix { op.data.len() / op.groups } else { 0 };
            let chunk = if matrix {
                tile_rows(limit, limits.max_compute_workgroups_per_dimension, stride)?
            } else {
                op.groups
            };
            for first in (0..op.groups).step_by(chunk) {
                let count = chunk.min(op.groups - first);
                let mut args = op.args;
                args[1] += first as u32;
                let data = if matrix {
                    &op.data[first * stride..(first + count) * stride]
                } else {
                    op.data
                };
                let buf;
                let weights = if data.is_empty() {
                    &self.empty
                } else {
                    buf = try_storage(dev, op.entry, data.len())?;
                    let scope = dev.push_error_scope(ErrorFilter::OutOfMemory);
                    self.gpu.queue.write_buffer(&buf, 0, data);
                    if let Some(error) = cubecl::future::block_on(scope.pop()) {
                        anyhow::bail!(
                            "cannot stage {} bytes of dense weights: {error}",
                            data.len()
                        );
                    }
                    &buf
                };
                let params = dev.create_buffer_init(&util::BufferInitDescriptor {
                    label: Some("dense parameters"),
                    contents: bytemuck::bytes_of(&args),
                    usage: BufferUsages::UNIFORM,
                });
                let buffers = [weights, &self.scratch, state, &params];
                let group = dev.create_bind_group(&BindGroupDescriptor {
                    label: Some(op.entry),
                    layout: &self.layout,
                    entries: &[0, 1, 2, 3].map(|binding| BindGroupEntry {
                        binding,
                        resource: buffers[binding as usize].as_entire_binding(),
                    }),
                });
                out.push(Dispatch {
                    pipeline: pipeline.clone(),
                    group,
                    rows: count as u32,
                });
            }
        }
        Ok(())
    }
}

pub struct Graph {
    gpu: &'static Gpu,
    scratch: Buffer,
    readback: Buffer,
    history: Vec<Buffer>,
    ops: Vec<Dispatch>,
    body: usize,
}

impl Graph {
    pub fn build(gpu: &'static Gpu, plan: &Plan<'_>, context: usize) -> Result<Self> {
        let dev = &gpu.raw_device;
        let mut compiler = Compiler::new(gpu);
        let mut ops = Vec::new();
        let mut history = Vec::new();
        for (i, layer) in plan.layers.iter().enumerate() {
            let words = if attention(i) {
                context * KV_WORDS
            } else {
                RECURRENT_WORDS
            };
            let state = try_storage(dev, "dense layer state", words * 4)?;
            compiler.compile(layer, &state, &mut ops)?;
            if !attention(i) {
                history.push(state);
            }
            // Bound temporary upload buffers independently of model size.
            if i % 2 == 1 {
                gpu.queue.submit([]);
                dev.poll(PollType::wait_indefinitely())?;
            }
        }
        let body = ops.len();
        compiler.compile(&plan.head, &history[0], &mut ops)?;
        gpu.queue.submit([]);
        dev.poll(PollType::wait_indefinitely())?;
        let readback = dev.create_buffer(&BufferDescriptor {
            label: Some("dense prediction"),
            size: 4,
            mapped_at_creation: false,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        });
        Ok(Self {
            gpu,
            scratch: compiler.scratch,
            readback,
            history,
            ops,
            body,
        })
    }

    pub fn step(&self, position: usize, embedding: &[f32], predict: bool) -> Result<Option<u32>> {
        let dev = &self.gpu.raw_device;
        let queue = &self.gpu.queue;
        let mut encoder = dev.create_command_encoder(&CommandEncoderDescriptor::default());
        if position == 0 {
            // KV is overwritten before reading each row. Only recurrent
            // history must be cleared between independent conversations.
            for state in &self.history {
                encoder.clear_buffer(state, 0, None);
            }
        }
        queue.write_buffer(
            &self.scratch,
            (POSITION * 4) as u64,
            bytemuck::bytes_of(&(position as f32)),
        );
        queue.write_buffer(
            &self.scratch,
            (STREAM * 4) as u64,
            bytemuck::cast_slice(embedding),
        );
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            let ops = if predict {
                &self.ops[..]
            } else {
                &self.ops[..self.body]
            };
            for op in ops {
                pass.set_pipeline(&op.pipeline);
                pass.set_bind_group(0, &op.group, &[]);
                pass.dispatch_workgroups(op.rows, 1, 1);
            }
        }
        if predict {
            encoder.copy_buffer_to_buffer(&self.scratch, (RESULT * 4) as u64, &self.readback, 0, 4);
        }
        queue.submit([encoder.finish()]);
        if !predict {
            if position % 16 == 15 {
                dev.poll(PollType::wait_indefinitely())?;
            }
            return Ok(None);
        }
        let slice = self.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        dev.poll(PollType::wait_indefinitely())?;
        rx.recv()??;
        let token = bytemuck::pod_read_unaligned::<f32>(&slice.get_mapped_range()) as u32;
        self.readback.unmap();
        ensure!(token < VOCAB as u32, "nonfinite logit in dense model");
        Ok(Some(token))
    }
}

#[test]
fn output_splits_on_whole_rows_at_either_limit() {
    assert_eq!(tile_rows(1024, 65535, 192).unwrap(), 5);
    assert_eq!(tile_rows(1024, 3, 192).unwrap(), 3);
    assert!(tile_rows(128, 65535, 192).is_err());
}
#[test]
#[ignore = "requires Vulkan"]
fn packed_dense_rows_match_host() -> Result<()> {
    use super::super::gguf::{
        Q3K, Q4K, Q5K, Q6K,
        dense::{Q3, Q4, Q5, Q6, decode},
    };
    let gpu = Gpu::open();
    let dev = &gpu.raw_device;
    let mut compiler = Compiler::new(gpu);
    let state = storage(dev, "test", 4);
    let input: Vec<f32> = (0..512).map(|i| (i % 31) as f32 / 31. - 0.5).collect();
    let mut ops = vec![];
    let mut reference = vec![];
    for (kind, stride) in [(Q3K, Q3), (Q4K, Q4), (Q5K, Q5), (Q6K, Q6)] {
        let mut data: Vec<u8> = (0..4 * stride).map(|i| (i * 29 + i / 7) as u8).collect();
        for b in data.chunks_exact_mut(stride) {
            let pos = if matches!(stride, Q3 | Q6) {
                stride - 2
            } else {
                0
            };
            b[pos..pos + 2].copy_from_slice(&half::f16::from_f32(0.001).to_le_bytes());
            if pos == 0 {
                b[2..4].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
            }
        }
        let op = Op {
            entry: "project",
            kind,
            groups: 2,
            args: [0, 512 + reference.len() as u32, 2, 0],
            data: &data,
        };
        compiler.compile(&[op], &state, &mut ops)?;
        for row in data.chunks_exact(stride * 2) {
            let expected: f32 = input
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let b = &row[i / 256 * stride..];
                    x * match stride {
                        Q3 => decode::<Q3>(b, i % 256),
                        Q4 => decode::<Q4>(b, i % 256),
                        Q5 => decode::<Q5>(b, i % 256),
                        _ => decode::<Q6>(b, i % 256),
                    }
                })
                .sum();
            reference.push(expected);
        }
    }
    gpu.queue
        .write_buffer(&compiler.scratch, 0, bytemuck::cast_slice(&input));
    let mut enc = dev.create_command_encoder(&CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_compute_pass(&ComputePassDescriptor::default());
        for op in ops {
            pass.set_pipeline(&op.pipeline);
            pass.set_bind_group(0, &op.group, &[]);
            pass.dispatch_workgroups(op.rows, 1, 1);
        }
    }
    let read = dev.create_buffer(&BufferDescriptor {
        label: None,
        size: 32,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(&compiler.scratch, 512 * 4, &read, 0, 32);
    gpu.queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..)
        .map_async(MapMode::Read, move |r| tx.send(r).unwrap());
    dev.poll(PollType::wait_indefinitely())?;
    rx.recv()??;
    let range = read.slice(..).get_mapped_range();
    for (actual, expected) in bytemuck::cast_slice::<_, f32>(&range).iter().zip(reference) {
        assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
    }
    Ok(())
}
