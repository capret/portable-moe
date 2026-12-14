//! DeepSeek-V4.1-Flash-1017 text blocks 0 and 1. Checkpoint-backed
//! validation of the sliding-window layers before compressed attention.
mod device;
mod engram;
mod math;
mod weights;

use crate::gpu::buffer::try_storage;
use anyhow::{Context, Result, ensure};
use device::{Device, Matrix};
use math::{Mixing, bf, collapse, norm, project, quantize, rotate};
use safetensors::Dtype;
use serde::Serialize;
use std::{collections::VecDeque, path::Path, time::Instant};
use weights::{Expert, Source, Weights};

const WIDTH: usize = 5120;
const WINDOW: usize = 128;
pub const DEFAULT_DIR: &str = "artifacts/deepseek41";
pub const REPLAY: [u32; 4] = [0, 19923, 2058, 3];

struct Attention {
    query_a: Matrix,
    query_b: Matrix,
    kv: Matrix,
    output_a: Matrix,
    output_b: Matrix,
    input_norm: Vec<f32>,
    query_norm: Vec<f32>,
    kv_norm: Vec<f32>,
    sink: wgpu::Buffer,
    window: wgpu::Buffer,
}

impl Attention {
    fn load(dev: &Device, w: &Weights<'_>) -> Result<Self> {
        Ok(Self {
            query_a: w.packed(dev, "attn.wq_a", [1280, WIDTH], false)?,
            query_b: w.packed(dev, "attn.wq_b", [64 * 512, 1280], false)?,
            kv: w.packed(dev, "attn.wkv", [512, WIDTH], false)?,
            output_a: w.packed(dev, "attn.wo_a", [8192, 4096], false)?,
            output_b: w.packed(dev, "attn.wo_b", [WIDTH, 8192], false)?,
            input_norm: w.norm("attn_norm.weight", WIDTH)?,
            query_norm: w.norm("attn.q_norm.weight", 1280)?,
            kv_norm: w.norm("attn.kv_norm.weight", 512)?,
            sink: w.vector(dev, "attn.attn_sink", 64)?,
            window: try_storage(&dev.gpu.raw_device, "DeepSeek window", WINDOW * 512 * 4)?,
        })
    }

    fn step(&self, dev: &Device, embedding: &[f32], pos: usize) -> Result<Vec<f32>> {
        let mut x = norm(embedding, &self.input_norm);
        quantize(&mut x);
        let mut latent = norm(&project(dev, &self.query_a, &x)?, &self.query_norm);
        quantize(&mut latent);
        let mut q = project(dev, &self.query_b, &latent)?;
        rotate(&mut q, pos, false);
        let mut kv = norm(&project(dev, &self.kv, &x)?, &self.kv_norm);
        rotate(&mut kv, pos, false);
        quantize(&mut kv);
        dev.gpu.queue.write_buffer(
            &self.window,
            ((pos % WINDOW) * 512 * 4) as u64,
            bytemuck::cast_slice(&kv),
        );
        let mut value = dev.attend(&q, &self.window, &self.sink, (pos + 1).min(WINDOW))?;
        rotate(&mut value, pos, true);
        quantize(&mut value);
        // Eight groups each project 4096 values to 1024 channels.
        let mut grouped = project(dev, &self.output_a, &value)?;
        quantize(&mut grouped);
        project(dev, &self.output_b, &grouped)
    }
}

impl Expert {
    fn run(&self, dev: &Device, quantized_input: &[f32], weight: f32) -> Result<Vec<f32>> {
        let mut gate = project(dev, &self.gate, quantized_input)?;
        let up = project(dev, &self.up, quantized_input)?;
        for (g, u) in gate.iter_mut().zip(up) {
            let a = g.min(10.);
            *g = bf(a / (1. + (-a).exp()) * u.clamp(-10., 10.) * weight);
        }
        quantize(&mut gate);
        project(dev, &self.down, &gate)
    }
}

#[derive(Serialize, Debug)]
pub struct CacheStats {
    pub capacity: usize,
    pub hits: usize,
    pub loads: usize,
    pub evictions: usize,
    pub uploaded_bytes: u64,
}

struct Cache<'a> {
    root: &'a Path,
    sliced: bool,
    entries: VecDeque<(usize, Expert)>,
    stats: CacheStats,
}

impl<'a> Cache<'a> {
    fn new(root: &'a Path, sliced: bool, dev: &Device, cap_mib: Option<u32>) -> Result<Self> {
        dev.gpu.queue.submit([]);
        dev.gpu
            .raw_device
            .poll(wgpu::PollType::wait_indefinitely())?;
        let free = dev.gpu.memory_budget().map_or(6 * Expert::BYTES, |b| {
            b.available()
                .saturating_sub(u64::from(b.reserve_mib()) << 20)
        });
        let bytes = cap_mib.map_or(free, |m| free.min(u64::from(m) << 20));
        let capacity = (bytes / Expert::BYTES).min(384) as usize;
        ensure!(
            capacity > 0,
            "at least one {}-byte routed expert must fit",
            Expert::BYTES
        );
        Ok(Self {
            root,
            sliced,
            entries: VecDeque::new(),
            stats: CacheStats {
                capacity,
                hits: 0,
                loads: 0,
                evictions: 0,
                uploaded_bytes: 0,
            },
        })
    }

    fn get(&mut self, dev: &Device, w: &Weights<'_>, id: usize) -> Result<&Expert> {
        if let Some(pos) = self.entries.iter().position(|(key, _)| *key == id) {
            self.stats.hits += 1;
            let entry = self.entries.remove(pos).unwrap();
            self.entries.push_back(entry);
        } else {
            if self.entries.len() == self.stats.capacity {
                self.entries.pop_front();
                self.stats.evictions += 1;
            }
            let expert = if self.sliced {
                Expert::from_slice(dev, self.root, w.layer, id)?
            } else {
                Expert::load(dev, w, Some(id))?
            };
            self.entries.push_back((id, expert));
            self.stats.loads += 1;
            self.stats.uploaded_bytes += Expert::BYTES;
        }
        Ok(&self.entries.back().unwrap().1)
    }
}

#[derive(Serialize)]
pub struct Report {
    pub model: &'static str,
    pub revision: &'static str,
    pub adapter: String,
    pub layer: usize,
    pub tokens: Vec<u32>,
    pub experts: Vec<[usize; 6]>,
    pub weights: Vec<[f32; 6]>,
    pub cache: CacheStats,
    pub elapsed_ms: f64,
}

/// Full intermediate values are returned for independent numerical checks.
#[derive(Serialize)]
pub struct Output {
    #[serde(flatten)]
    pub report: Report,
    pub attention: Vec<Vec<f32>>,
    pub next_pre: Vec<[f32; 4]>,
    pub streams: Vec<Vec<f32>>,
}

/// Run the first one or two blocks over token IDs. All source files
/// must stay immutable until this returns. Only one layer resides on GPU.
pub fn run(
    root: &Path,
    tokens: &[u32],
    cap_mib: Option<u32>,
    layers: usize,
) -> Result<Vec<Output>> {
    ensure!(
        (1..=2).contains(&layers),
        "expected one or two DeepSeek blocks"
    );
    ensure!(
        !tokens.is_empty() && tokens.len() <= WINDOW + 1 && tokens.iter().all(|&id| id < 129280),
        "expected 1..=129 token IDs below 129280 for a block check"
    );
    let dev = Device::new()?;
    let mut outputs = Vec::with_capacity(layers);
    for layer in 0..layers {
        let next = run_block(&dev, root, tokens, cap_mib, layer, outputs.last())
            .with_context(|| format!("DeepSeek block {layer}"))?;
        outputs.push(next);
    }
    Ok(outputs)
}

fn run_block(
    dev: &Device,
    root: &Path,
    tokens: &[u32],
    cap_mib: Option<u32>,
    layer: usize,
    previous: Option<&Output>,
) -> Result<Output> {
    let source = Source::open_at(root, layer)
        .context("run tools/fetch_deepseek_block.py or supply original shards")?;
    let w = source.weights()?;
    let engram = source
        .engram()?
        .map(|table| engram::Engram::load(dev, root, table, tokens))
        .transpose()?;
    let attn_mix = Mixing::load(dev, &w, "attn")?;
    let ffn_mix = Mixing::load(dev, &w, "ffn")?;
    let attn = Attention::load(dev, &w)?;
    let ffn_norm = w.norm("ffn_norm.weight", WIDTH)?;
    let router = w.unscaled(dev, "ffn.gate.weight", [384, WIDTH], Dtype::BF16)?;
    let bias = w.vector(dev, "ffn.gate.bias", 384)?;
    let shared = Expert::load(dev, &w, None)?;
    let mut cache = Cache::new(root, source.sliced, dev, cap_mib)?;
    let mut attention = vec![];
    let mut streams = vec![];
    let mut next_pre = vec![];
    let mut experts = vec![];
    let mut weights = vec![];
    let start = Instant::now();
    for (pos, &token) in tokens.iter().enumerate() {
        let (residual, input) = match (previous, &engram) {
            (Some(p), Some(table)) => {
                let residual = table.apply(dev, pos, &p.streams[pos])?;
                let x = collapse(&residual, p.next_pre[pos]);
                (residual, x)
            }
            (None, None) => {
                let embedding = source.embedding(&w, token)?;
                (embedding.repeat(4), embedding)
            }
            _ => anyhow::bail!("unexpected layer inputs"),
        };
        let a = attn_mix.compute(dev, &residual)?;
        // The first pre-mix selects stream zero. Each later sublayer
        // consumes the pre-mix calculated by the preceding sublayer.
        let output = attn.step(dev, &input, pos)?;
        let residual = a.expand(&residual, &output);
        attention.push(output);
        let f = ffn_mix.compute(dev, &residual)?;
        let mut x = norm(&collapse(&residual, a.pre), &ffn_norm);
        let logits = dev.project(&router, &x)?;
        let (ids, probs) = dev.route(&logits, &bias)?;
        experts.push(ids);
        weights.push(probs);
        quantize(&mut x);
        let mut sum = vec![0f32; WIDTH];
        let mut selected = std::array::from_fn::<_, 6, _>(|i| (ids[i], probs[i]));
        selected.sort_by_key(|&(id, _)| id);
        for (id, p) in selected {
            let expert = cache.get(dev, &w, id)?;
            for (acc, value) in sum.iter_mut().zip(expert.run(dev, &x, p)?) {
                *acc += value;
            }
        }
        for (acc, value) in sum.iter_mut().zip(shared.run(dev, &x, 1.)?) {
            *acc = bf(*acc + value);
        }
        let final_streams = f.expand(&residual, &sum);
        ensure!(
            final_streams.iter().chain(&f.pre).all(|v| v.is_finite()),
            "nonfinite stream"
        );
        streams.push(final_streams);
        next_pre.push(f.pre);
    }
    let report = Report {
        model: weights::SOURCE,
        revision: weights::REVISION,
        adapter: dev.gpu.name().into(),
        layer,
        tokens: tokens.to_vec(),
        experts,
        weights,
        cache: cache.stats,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.,
    };
    Ok(Output {
        report,
        attention,
        next_pre,
        streams,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_block_checks_before_device_setup() {
        for (tokens, layers) in [
            (&[][..], 1),
            (&[129280][..], 2),
            (&REPLAY[..], 0),
            (&REPLAY[..], 3),
        ] {
            assert!(run(Path::new(DEFAULT_DIR), tokens, None, layers).is_err());
        }
    }

    #[test]
    #[ignore = "Vulkan and the DeepSeek checkpoint slices"]
    fn deepseek_block_replay() -> Result<()> {
        let root = Path::new(DEFAULT_DIR);
        let auto = run(root, &REPLAY, None, 2)?;
        let limited = run(root, &REPLAY, Some(18), 2)?;
        let expected = [
            [
                [250, 215, 104, 209, 236, 275],
                [250, 206, 124, 155, 254, 340],
                [206, 256, 250, 242, 124, 277],
                [155, 206, 198, 231, 152, 250],
            ],
            [
                [382, 349, 334, 369, 49, 80],
                [382, 105, 310, 362, 355, 144],
                [382, 78, 227, 101, 194, 348],
                [382, 227, 78, 73, 36, 7],
            ],
        ];
        for layer in 0..2 {
            let (a, b) = (&auto[layer], &limited[layer]);
            assert_eq!(a.report.experts, expected[layer]);
            assert_eq!(a.report.experts, b.report.experts);
            assert_eq!(a.report.weights, b.report.weights);
            assert_eq!(a.next_pre, b.next_pre);
            assert_eq!(a.attention, b.attention);
            assert_eq!(a.streams, b.streams);
            assert_eq!(b.report.cache.capacity, 1);
            assert_eq!(b.report.cache.evictions, 23);
            assert_eq!(a.report.cache.hits + a.report.cache.loads, 24);
            assert_eq!(
                a.report.cache.uploaded_bytes,
                a.report.cache.loads as u64 * Expert::BYTES
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_window_and_router() -> Result<()> {
        let dev = Device::new()?;
        let mut bias = [0f32; 384];
        bias[382] = 1.;
        let buf = dev.upload("test bias", bytemuck::cast_slice(&bias))?;
        let (ids, weights) = dev.route(&[0.; 384], &buf)?;
        assert_eq!(ids, [382, 0, 1, 2, 3, 4]);
        assert!(weights.iter().all(|v| (*v - 0.25).abs() < 1e-6));

        // Equal logits including the sink. Verify the inactive tail, a
        // full window, then replacement of the first position at wrap.
        let mut values = vec![1f32; WINDOW * 512];
        values[..512].fill(2.);
        let kv = dev.upload("test kv", bytemuck::cast_slice(&values))?;
        let sink = dev.upload("test sink", bytemuck::cast_slice(&[0f32; 64]))?;
        let query = vec![0.; 64 * 512];
        for n in [1, 4, WINDOW] {
            let output = dev.attend(&query, &kv, &sink, n)?;
            assert!(output.iter().all(|v| *v == 1.));
        }
        dev.gpu
            .queue
            .write_buffer(&kv, 0, bytemuck::cast_slice(&[0f32; 512]));
        let output = dev.attend(&query, &kv, &sink, WINDOW)?;
        assert!(output.iter().all(|v| *v == bf(127. / 129.)));
        Ok(())
    }
}
