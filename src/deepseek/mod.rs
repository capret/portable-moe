//! DeepSeek-V4.1-Flash-1017 checkpoint-backed validation of the local
//! layers, shared compressed KV and independent index refreshes.
mod compression;
mod device;
mod engram;
mod head;
mod math;
mod shared;
mod weights;

use anyhow::{Context, Result, ensure};
use device::{Device, Matrix};
pub use head::{Prediction, predict_from_trace};
use math::{Mixing, Rotary, bf, collapse, norm, project, quantize};
use safetensors::Dtype;
use serde::Serialize;
use std::{collections::VecDeque, path::Path, time::Instant};
use weights::{Expert, Source, Weights};

const WIDTH: usize = 5120;
const WINDOW: usize = 128;
// Include the first query with more completed pairs than the indexer
// can select. The replay keeps full intermediate tensors for comparison.
const MAX_REPLAY: usize = 2 * (compression::TOPK + 1);
pub const BLOCKS: usize = 40;
pub const DEFAULT_DIR: &str = "artifacts/deepseek41";
pub const REPLAY: [u32; 4] = [0, 19923, 2058, 3];

// The KV source projects rows and keys. A later indexer only updates
// the selected positions. Other layers receive read-only access.
enum History<'a> {
    Local,
    Source(&'a mut shared::Cache, Box<compression::Compressor>),
    Refresh(&'a mut shared::Cache, Box<compression::Indexer>),
    Consumer(&'a shared::Cache),
}

struct Attention<'a> {
    rope: Rotary,
    history: History<'a>,
    query_a: Matrix,
    query_b: Matrix,
    kv: Matrix,
    output_a: Matrix,
    output_b: Matrix,
    input_norm: Vec<f32>,
    query_norm: Vec<f32>,
    kv_norm: Vec<f32>,
    window: wgpu::Buffer,
}

impl<'a> Attention<'a> {
    fn load(
        dev: &Device,
        w: &Weights<'_>,
        tokens: usize,
        group: &'a mut Option<shared::Cache>,
    ) -> Result<Self> {
        let history = match shared::index_for(w.layer)? {
            None => History::Local,
            Some(index) if index == w.layer && index > shared::CANDIDATE_SOURCE => {
                let cache = group.as_mut().context("missing candidate source")?;
                cache.begin_refresh(index, tokens)?;
                History::Refresh(cache, Box::new(compression::Indexer::load(dev, w)?))
            }
            Some(source) if source == w.layer => {
                let cache = match group {
                    Some(cache) => {
                        cache.restart(dev, source, tokens)?;
                        cache
                    }
                    None => group.insert(shared::Cache::new(dev, tokens, source)?),
                };
                History::Source(
                    cache,
                    Box::new(compression::Compressor::load(dev, w, tokens)?),
                )
            }
            Some(source) => History::Consumer(
                group
                    .as_ref()
                    .context("missing compressed source block")?
                    .for_consumer(source, tokens)?,
            ),
        };
        Ok(Self {
            rope: Rotary::new(!matches!(history, History::Local)),
            history,
            query_a: w.packed(dev, "attn.wq_a", [1280, WIDTH], false)?,
            query_b: w.packed(dev, "attn.wq_b", [64 * 512, 1280], false)?,
            kv: w.packed(dev, "attn.wkv", [512, WIDTH], false)?,
            output_a: w.packed(dev, "attn.wo_a", [8192, 4096], false)?,
            output_b: w.packed(dev, "attn.wo_b", [WIDTH, 8192], false)?,
            input_norm: w.norm("attn_norm.weight", WIDTH)?,
            query_norm: w.norm("attn.q_norm.weight", 1280)?,
            kv_norm: w.norm("attn.kv_norm.weight", 512)?,
            window: dev.local_window(&w.floats("attn.attn_sink", 64)?)?,
        })
    }

    fn step(&mut self, dev: &Device, embedding: &[f32], pos: usize) -> Result<Vec<f32>> {
        let mut x = norm(embedding, &self.input_norm);
        let unquantized =
            matches!(self.history, History::Source(..) | History::Refresh(..)).then(|| x.clone());
        quantize(&mut x);
        let mut latent = norm(&project(dev, &self.query_a, &x)?, &self.query_norm);
        quantize(&mut latent);
        let mut q = project(dev, &self.query_b, &latent)?;
        self.rope.rotate::<512>(&mut q, pos, false);
        let mut kv = norm(&project(dev, &self.kv, &x)?, &self.kv_norm);
        self.rope.rotate::<512>(&mut kv, pos, false);
        quantize(&mut kv);
        dev.gpu.queue.write_buffer(
            &self.window,
            ((pos % WINDOW) * 512 * 4) as u64,
            bytemuck::cast_slice(&kv),
        );
        let selection = match &mut self.history {
            History::Local => None,
            History::Source(cache, c) => {
                c.step(
                    dev,
                    cache,
                    &self.rope,
                    unquantized.as_deref().unwrap(),
                    &latent,
                )?;
                Some(cache.selection(pos)?)
            }
            History::Refresh(cache, index) => {
                index.refresh(
                    dev,
                    cache,
                    &self.rope,
                    unquantized.as_deref().unwrap(),
                    &latent,
                )?;
                Some(cache.selection(pos)?)
            }
            History::Consumer(cache) => Some(cache.selection(pos)?),
        };
        let mut value = dev.attend(&q, &self.window, (pos + 1).min(WINDOW), selection)?;
        self.rope.rotate::<512>(&mut value, pos, true);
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
            *g = bf(a / (1. + math::exp32(-a)) * u.clamp(-10., 10.) * weight);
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shared_attention: Option<shared::Report>,
    pub dispatch_pause_ms: u16,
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
    #[serde(flatten)]
    pub compression: Option<compression::Trace>,
    #[serde(flatten)]
    pub index: Option<compression::IndexTrace>,
}

/// Run a prefix of the text backbone. All source files
/// must stay immutable until this returns. One layer's weights reside on
/// the GPU at a time. The shared cache belongs to this invocation only.
pub fn run(
    root: &Path,
    tokens: &[u32],
    cap_mib: Option<u32>,
    layers: usize,
) -> Result<Vec<Output>> {
    run_paced(root, tokens, cap_mib, layers, 0)
}

/// Run the same check with an optional idle interval after each compute
/// readback. The reported block time includes the pauses. Individual
/// dispatches and transfer sizes are unchanged.
pub fn run_paced(
    root: &Path,
    tokens: &[u32],
    cap_mib: Option<u32>,
    layers: usize,
    dispatch_pause_ms: u16,
) -> Result<Vec<Output>> {
    ensure!(
        (1..=BLOCKS).contains(&layers),
        "expected 1..={BLOCKS} DeepSeek blocks"
    );
    ensure!(
        !tokens.is_empty() && tokens.len() <= MAX_REPLAY && tokens.iter().all(|&id| id < 129280),
        "expected 1..={MAX_REPLAY} token IDs below 129280 for a block check"
    );
    let mut dev = Device::new()?;
    dev.dispatch_pause_ms = dispatch_pause_ms;
    let mut outputs = Vec::with_capacity(layers);
    let mut group = None;
    for layer in 0..layers {
        let next = run_block(
            &dev,
            root,
            tokens,
            cap_mib,
            layer,
            outputs.last(),
            &mut group,
        )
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
    group: &mut Option<shared::Cache>,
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
    let mut attn = Attention::load(dev, &w, tokens.len(), group)?;
    let uploaded_before = match &attn.history {
        History::Local => 0,
        History::Source(cache, _) | History::Refresh(cache, _) => cache.uploaded_bytes(),
        History::Consumer(cache) => cache.uploaded_bytes(),
    };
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
            (Some(p), table) => {
                let residual = if let Some(table) = table {
                    table.apply(dev, pos, &p.streams[pos])?
                } else {
                    p.streams[pos].clone()
                };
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
        let logits: Vec<f32> = dev
            .project_control(&router, &x)?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let (ids, probs) = dev.route(&logits, &bias)?;
        experts.push(ids);
        weights.push(probs);
        quantize(&mut x);
        // MoE.forward adds BF16 contributions in increasing expert ID
        // order in FP32, then adds the shared expert. Widening this sum
        // changes BF16 ties and the next block's mixing coefficients.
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
    let (shared_attention, compression, index) = match attn.history {
        History::Local => (None, None, None),
        History::Source(cache, c) => {
            let (kv, index) = c.finish(cache)?;
            (Some(cache.report(uploaded_before)?), Some(kv), Some(index))
        }
        History::Refresh(cache, index) => (
            Some(cache.report(uploaded_before)?),
            None,
            Some(index.trace),
        ),
        History::Consumer(cache) => (Some(cache.report(uploaded_before)?), None, None),
    };
    let report = Report {
        shared_attention,
        model: weights::SOURCE,
        revision: weights::REVISION,
        adapter: dev.gpu.name().into(),
        layer,
        tokens: tokens.to_vec(),
        experts,
        weights,
        cache: cache.stats,
        dispatch_pause_ms: dev.dispatch_pause_ms,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.,
    };
    Ok(Output {
        report,
        compression,
        index,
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
            (&REPLAY[..], BLOCKS + 1),
        ] {
            assert!(run(Path::new(DEFAULT_DIR), tokens, None, layers).is_err());
        }
    }

    #[test]
    #[ignore = "Vulkan and the DeepSeek checkpoint slices"]
    fn deepseek_block_replay() -> Result<()> {
        let root = Path::new(DEFAULT_DIR);
        let auto = run(root, &REPLAY, None, BLOCKS)?;
        let limited = run(root, &REPLAY, Some(18), BLOCKS)?;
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
            [
                [222, 323, 217, 365, 85, 102],
                [222, 348, 284, 353, 90, 218],
                [222, 353, 228, 348, 313, 218],
                [222, 44, 90, 284, 353, 202],
            ],
        ];
        // The paired source traces outlive the reused GPU buffer.
        assert_ne!(auto[2].compression, auto[8].compression);
        assert_ne!(auto[8].compression, auto[14].compression);
        let short = run(root, &REPLAY[..3], None, BLOCKS)?;
        for source in [2, 8, 14] {
            let trace = auto[source].compression.as_ref().unwrap();
            let index = auto[source].index.as_ref().unwrap();
            assert_eq!(index.indices, [vec![], vec![0], vec![0], vec![0, 1]]);
            assert_eq!(trace.compressed.len(), 2);
            assert!(trace.candidate_blocks.is_none());
            let prefix = short[source].compression.as_ref().unwrap();
            assert_eq!(prefix.compressed, trace.compressed[..1]);
            assert_eq!(
                short[source].index.as_ref().unwrap().index_scores,
                index.index_scores[..3]
            );
        }
        let trace = auto[20].compression.as_ref().unwrap();
        assert_eq!(trace.compressed.len(), 4);
        assert_eq!(
            auto[20].index.as_ref().unwrap().indices,
            [vec![0], vec![0, 1], vec![0, 1, 2], vec![0, 1, 2, 3]]
        );
        assert_eq!(trace.candidate_blocks.as_ref().unwrap(), &vec![vec![0]; 4]);
        let prefix = short[20].compression.as_ref().unwrap();
        assert_eq!(prefix.compressed, trace.compressed[..3]);
        assert_eq!(
            prefix.index_keys.as_ref().unwrap(),
            &trace.index_keys.as_ref().unwrap()[..3]
        );
        for layer in [20, 24, 28, 32, 36] {
            let index = auto[layer].index.as_ref().unwrap();
            assert_eq!(
                short[layer].index.as_ref().unwrap().index_scores,
                index.index_scores[..3]
            );
            if layer > 20 {
                assert_ne!(
                    index.index_scores,
                    auto[layer - 4].index.as_ref().unwrap().index_scores
                );
            }
        }
        assert_eq!(prefix.candidate_blocks.as_ref().unwrap(), &vec![vec![0]; 3]);
        for (block, ids) in auto.iter().zip(expected) {
            assert_eq!(block.report.experts, ids);
        }
        let mut uploaded = 0;
        for layer in 0..BLOCKS {
            let (a, b) = (&auto[layer], &limited[layer]);
            assert_eq!(short[layer].streams, a.streams[..3]);
            assert_eq!(short[layer].attention, a.attention[..3]);
            assert_eq!(short[layer].report.experts, a.report.experts[..3]);
            assert_eq!(short[layer].report.weights, a.report.weights[..3]);
            assert_eq!(short[layer].next_pre, a.next_pre[..3]);
            assert_eq!(a.report.shared_attention, b.report.shared_attention);
            let owner = shared::source_for(layer)?;
            let index = shared::index_for(layer)?;
            assert_eq!(a.index.is_some(), index == Some(layer));
            assert_eq!(a.index, b.index);
            assert_eq!(a.compression.is_some(), owner == Some(layer));
            if let Some(source) = owner {
                let info = a.report.shared_attention.as_ref().unwrap();
                assert_eq!(info.source_layer, source);
                assert_eq!(Some(info.index_source_layer), index);
                let earlier = short[layer].report.shared_attention.as_ref().unwrap();
                if source == 20 {
                    assert_eq!(
                        (info.kv_rows, info.index_entries, info.uploaded_bytes),
                        (4, 10, if layer == source { 1192 } else { 0 })
                    );
                    assert_eq!((earlier.kv_rows, earlier.index_entries), (3, 6));
                    assert_eq!(
                        earlier.uploaded_bytes,
                        if layer == source { 888 } else { 0 }
                    );
                } else {
                    assert_eq!((info.kv_rows, info.index_entries), (2, 4));
                    assert_eq!((earlier.kv_rows, earlier.index_entries), (1, 2));
                    assert_eq!(info.uploaded_bytes, if layer == source { 592 } else { 0 });
                }
                uploaded += info.uploaded_bytes;
            } else {
                assert!(a.report.shared_attention.is_none());
            }
            assert_eq!(a.report.experts, b.report.experts);
            assert_eq!(a.report.weights, b.report.weights);
            assert_eq!(a.compression, b.compression);
            assert_eq!(a.next_pre, b.next_pre);
            assert_eq!(a.attention, b.attention);
            assert_eq!(a.streams, b.streams);
            assert_eq!(b.report.cache.capacity, 1);
            assert_eq!(b.report.cache.evictions + 1, b.report.cache.loads);
            assert_eq!(b.report.cache.hits + b.report.cache.loads, 24);
            assert_eq!(a.report.cache.hits + a.report.cache.loads, 24);
            assert_eq!(
                a.report.cache.uploaded_bytes,
                a.report.cache.loads as u64 * Expert::BYTES
            );
        }
        assert_eq!(uploaded, 3 * 592 + 1192);

        // Control: discard all cached state before each consumer, then
        // recompute the source from its original input. This
        // isolates sharing from CPU/GPU rounding differences.
        let dev = Device::new()?;
        let mut rebuilt_bytes = 0;
        for layer in 0..BLOCKS {
            let Some(owner) = shared::source_for(layer)? else {
                continue;
            };
            if layer == owner {
                continue;
            }
            let mut fresh = None;
            let source = run_block(
                &dev,
                root,
                &REPLAY,
                None,
                owner,
                Some(&auto[owner - 1]),
                &mut fresh,
            )?;
            rebuilt_bytes += source.report.shared_attention.unwrap().uploaded_bytes;
            assert_eq!(source.compression, auto[owner].compression);
            let index = shared::index_for(layer)?.unwrap();
            if index != owner && layer != index {
                let refreshed = run_block(
                    &dev,
                    root,
                    &REPLAY,
                    None,
                    index,
                    Some(&auto[index - 1]),
                    &mut fresh,
                )?;
                assert_eq!(refreshed.index, auto[index].index);
            }
            let control = run_block(
                &dev,
                root,
                &REPLAY,
                None,
                layer,
                Some(&auto[layer - 1]),
                &mut fresh,
            )?;
            assert_eq!(control.index, auto[layer].index);
            assert_eq!(control.report.experts, auto[layer].report.experts);
            assert_eq!(control.report.weights, auto[layer].report.weights);
            assert_eq!(control.attention, auto[layer].attention);
            assert_eq!(control.next_pre, auto[layer].next_pre);
            assert_eq!(control.streams, auto[layer].streams);
        }
        assert_eq!(rebuilt_bytes, 5 * 3 * 592 + 19 * 1192);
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

        // log(1+exp(x)) in FP32 rounds these two to the same value.
        // Preserve the larger score instead of breaking a false tie by ID.
        let no_bias = dev.upload("no bias", bytemuck::cast_slice(&[0f32; 384]))?;
        let mut close = [-20.; 384];
        close[..5].fill(1.);
        close[5] = -6.;
        close[6] = -5.99999;
        let (ordered, _) = dev.route(&close, &no_bias)?;
        assert_eq!(ordered, [0, 1, 2, 3, 4, 6]);

        // Equal logits including the sink. Verify the inactive tail, a
        // full window, then replacement of the first position at wrap.
        let mut values = vec![1f32; WINDOW * 512];
        values[..512].fill(2.);
        let kv = dev.local_window(&[0.; 64])?;
        dev.gpu
            .queue
            .write_buffer(&kv, 0, bytemuck::cast_slice(&values));
        let query = vec![0.; 64 * 512];
        for n in [1, 4, WINDOW] {
            let output = dev.attend(&query, &kv, n, None)?;
            assert!(output.iter().all(|v| *v == 1.));
        }
        dev.gpu
            .queue
            .write_buffer(&kv, 0, bytemuck::cast_slice(&[0f32; 512]));
        let output = dev.attend(&query, &kv, WINDOW, None)?;
        assert!(output.iter().all(|v| *v == bf(127. / 129.)));
        Ok(())
    }
}
