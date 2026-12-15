//! Token-major decoding with a CPU reference and an optional wgpu device.
//! Both paths map one text block at a time. The CPU visits experts serially.
//! The device path overlaps reads of up to six selected experts.
mod attention;
mod prefetch;
mod projection;
mod resident;
use super::{
    BLOCKS, MAX_REPLAY, WIDTH,
    device::{Device, RoutedInput, WeightCache, WeightStats, Work},
    engram, head,
    math::{self, bf, collapse, norm, quantize},
    weights::{self, Source, Weights},
};
use anyhow::{Context, Result, ensure};
use projection::Compute;
use serde::Serialize;
use std::{fs::File, io::BufReader, path::Path, time::Instant};

const EOS: u32 = 1;

pub enum Prompt<'a> {
    Replay(&'a Path),
    Tokens(&'a [u32]),
}

#[derive(Serialize)]
pub struct Generation {
    pub tokens: Vec<u32>,
    pub generated: Vec<u32>,
    steps: Vec<Step>,
    pub timing: Timing,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wgpu: Option<DeviceReport>,
}

/// Wall time from the start of model execution. Adapter and pipeline
/// initialization, JSON serialization and process shutdown are excluded.
#[derive(Default, Serialize)]
pub struct Timing {
    pub first_prediction_ms: f64,
    pub decode_ms: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_tokens_per_second: Option<f64>,
    /// Host time including waits, across newly evaluated positions only.
    pub stages: Stages,
}

#[derive(Default, Serialize)]
pub struct Stages {
    pub attention_ms: f64,
    pub routing_ms: f64,
    pub experts_ms: f64,
    pub head_ms: f64,
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

#[derive(Serialize)]
pub struct DeviceReport {
    pub adapter: String,
    pub dispatch_pause_ms: u16,
    #[serde(flatten)]
    pub work: Work,
    pub weights: WeightStats,
}

#[derive(Serialize)]
struct Step {
    #[serde(flatten)]
    prediction: head::Prediction,
    layers: Vec<LayerOutput>,
}

#[derive(Default, Serialize)]
struct LayerOutput {
    experts: [usize; 6],
    weights: [f32; 6],
    attention: Vec<f32>,
    streams: Vec<f32>,
    next_pre: [f32; 4],
}

fn embedding(
    root: &Path,
    source: &Source,
    w: &Weights<'_>,
    token: u32,
    pos: usize,
) -> Result<Vec<f32>> {
    let extra = root.join(format!("extra-0-{pos}.safetensors"));
    if source.sliced && extra.is_file() {
        let bytes = weights::open(&extra)?;
        let row = Weights::read(&bytes, true, 0)?;
        if let Ok(v) = source.embedding(&row, token) {
            return Ok(v);
        }
    }
    source.embedding(w, token)
}

// An extension contains only hashed rows. The projection and scales
// stay in the base fixture. Full shards use the original table directly.
fn apply_engram(
    compute: Compute<'_>,
    root: &Path,
    source: &Source,
    streams: &[f32],
    tokens: &[u32],
) -> Result<Vec<f32>> {
    let Some(table) = source.engram()? else {
        return Ok(streams.to_vec());
    };
    let (ids, pad) = engram::token_ids(root, tokens)?;
    let rows = engram::layout(table.layer)
        .context("missing Engram layout")?
        .rows(&ids, pad);
    let pos = tokens.len() - 1;
    let extra = root.join(format!("extra-{}-{pos}.safetensors", table.layer));
    let input = if source.sliced && extra.is_file() {
        let bytes = weights::open(&extra)?;
        let supplement = Weights::read(&bytes, true, table.layer)?;
        engram::gather(&supplement, rows)?
    } else {
        engram::gather(&table, rows)?
    };
    let projection = compute.packed(&table, "engram.wkv", &input, 5 * WIDTH, 1, false)?;
    engram::combine(
        streams,
        &table.engram_weights()?,
        &projection[4 * WIDTH..],
        |i| Ok(projection[i * WIDTH..][..WIDTH].to_vec()),
    )
}

fn route(logits: &[f32], bias: &[f32]) -> Result<([usize; 6], [f32; 6])> {
    let scores: Vec<_> = logits.iter().copied().map(math::routing_score).collect();
    ensure!(
        scores.len() == 384
            && scores.len() == bias.len()
            && scores.iter().chain(bias).all(|x| x.is_finite()),
        "invalid expert scores"
    );
    let mut ids: Vec<_> = (0..scores.len()).collect();
    ids.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])));
    let selected: [usize; 6] = std::array::from_fn(|i| ids[i]);
    Ok((selected, math::routing_weights(selected.map(|i| scores[i]))))
}

fn cpu_expert(w: &Weights<'_>, id: Option<usize>, x: &[f32], weight: f32) -> Result<Vec<f32>> {
    let name = id.map_or_else(
        || "ffn.shared_experts".to_owned(),
        |id| format!("ffn.experts.{id}"),
    );
    let project = |part: &str, x: &[f32], rows| {
        Compute::CPU.packed(w, &format!("{name}.{part}"), x, rows, 1, id.is_some())
    };
    let mut gate = project("w1", x, 2304)?;
    let up = project("w3", x, 2304)?;
    math::activate_expert(&mut gate, &up, weight);
    project("w2", &gate, WIDTH)
}

fn cpu_feed_forward(
    root: &Path,
    source: &Source,
    w: &Weights<'_>,
    x: &[f32],
    order: [(usize, f32); 6],
    (f, residual): (&math::Coefficients, &[f32]),
) -> Result<Vec<f32>> {
    let mut sum = vec![0.; WIDTH];
    for (id, weight) in order {
        let bytes;
        let slice;
        let expert = if source.sliced {
            let path = root.join(format!("expert-{}-{id}.safetensors", w.layer));
            bytes = weights::open(&path)
                .with_context(|| format!("missing routed expert {id} in block {}", w.layer))?;
            slice = Weights::read(&bytes, true, w.layer)?;
            &slice
        } else {
            w
        };
        for (acc, v) in sum.iter_mut().zip(cpu_expert(expert, Some(id), x, weight)?) {
            *acc += v;
        }
    }
    for (acc, v) in sum.iter_mut().zip(cpu_expert(w, None, x, 1.)?) {
        *acc = bf(*acc + v);
    }
    Ok(f.expand(residual, &sum))
}

struct Decoder<'a> {
    stages: Stages,
    readers: Option<prefetch::Readers>,
    root: &'a Path,
    compute: Compute<'a>,
    cache: attention::Cache,
    tokens: Vec<u32>,
}

impl Decoder<'_> {
    fn restore(&mut self, previous: &head::Block) -> Result<()> {
        let tokens = &previous.header.tokens;
        if previous.header.layer == 0 {
            let source = Source::open_at(self.root, 0)?;
            let w = source.weights()?;
            for (pos, &token) in tokens.iter().enumerate() {
                let x = embedding(self.root, &source, &w, token, pos)?;
                self.cache.append(self.compute, &w, &x, pos, true)?;
            }
        }
        let layer = previous.header.layer + 1;
        let source = Source::open_at(self.root, layer)?;
        let w = source.weights()?;
        for pos in 0..tokens.len() {
            let residual = apply_engram(
                Compute::CPU,
                self.root,
                &source,
                &previous.streams[pos],
                &tokens[..=pos],
            )?;
            let x = collapse(&residual, previous.next_pre[pos]);
            self.cache.append(self.compute, &w, &x, pos, true)?;
        }
        Ok(())
    }

    fn layer(
        &mut self,
        layer: usize,
        previous: &mut LayerOutput,
        capture: bool,
    ) -> Result<LayerOutput> {
        let start = Instant::now();
        let source = Source::open_at(self.root, layer)?;
        let w = source.weights()?;
        let pos = self.tokens.len() - 1;
        let pre = previous.next_pre;
        let mut host;
        let residual = if layer == 0 {
            host = embedding(self.root, &source, &w, self.tokens[pos], pos)?.repeat(4);
            &mut host
        } else if engram::layout(layer).is_some() {
            host = apply_engram(
                self.compute,
                self.root,
                &source,
                &previous.streams,
                &self.tokens,
            )?;
            &mut host
        } else {
            &mut previous.streams
        };
        // Only the CPU path materializes the FFN input. On the device
        // it must be consumed before another operation reuses the scratch.
        enum Prepared<'a> {
            Cpu(Vec<f32>, Vec<f32>),
            Gpu(&'a Device, &'a prefetch::Readers),
        }
        let (
            RoutedInput {
                attention,
                mixing: f,
                logits,
            },
            prepared,
        ) = if let Some((dev, readers)) = self.compute.0.zip(self.readers.as_ref()) {
            let input = self
                .cache
                .device_layer(dev, &w, (residual, pre), pos, capture)?;
            (input, Prepared::Gpu(dev, readers))
        } else {
            let a = projection::cpu_mixing(&w, "attn", residual)?;
            let input = collapse(residual, pre);
            let attention = self.cache.append(Compute::CPU, &w, &input, pos, false)?;
            let streams = a.expand(residual, &attention);
            let mut x = norm(
                &collapse(&streams, a.pre),
                &w.norm("ffn_norm.weight", WIDTH)?,
            );
            let mixing = projection::cpu_mixing(&w, "ffn", &streams)?;
            let logits = Compute::CPU.dense(&w, "ffn.gate.weight", &x, 384)?;
            quantize(&mut x);
            (
                RoutedInput {
                    attention,
                    mixing,
                    logits,
                },
                Prepared::Cpu(streams, x),
            )
        };
        self.stages.attention_ms += ms(start);
        let start = Instant::now();
        // The precise softplus and score normalization already run on
        // the host. Select here too, avoiding a round trip for six IDs.
        let (experts, weights) = route(&logits, &w.floats("ffn.gate.bias", 384)?)?;
        let mut order = std::array::from_fn(|i| (experts[i], weights[i]));
        order.sort_by_key(|&(id, _)| id);
        self.stages.routing_ms += ms(start);
        let start = Instant::now();
        let streams = match prepared {
            Prepared::Cpu(residual, x) => {
                cpu_feed_forward(self.root, &source, &w, &x, order, (&f, &residual))?
            }
            Prepared::Gpu(dev, readers) => readers.run(dev, (self.root, &source), &w, order, &f)?,
        };
        self.stages.experts_ms += ms(start);
        ensure!(
            streams.iter().chain(&f.pre).all(|v| v.is_finite()),
            "nonfinite stream"
        );
        Ok(LayerOutput {
            experts,
            weights,
            attention,
            streams,
            next_pre: f.pre,
        })
    }

    fn append(
        &mut self,
        token: u32,
        capture: bool,
    ) -> Result<(Vec<f32>, [f32; 4], Vec<LayerOutput>)> {
        if let Some(dev) = self.compute.0 {
            dev.weights
                .borrow_mut()
                .next_position(dev.gpu.memory_budget());
        }
        self.tokens.push(token);
        // The next ordinary block reads the previous streams together
        // with its attention mixing products. Finalize each trace then.
        let mut previous = LayerOutput {
            next_pre: [1., 0., 0., 0.],
            ..Default::default()
        };
        let mut layers = Vec::new();
        for layer in 0..BLOCKS {
            let block = self
                .layer(layer, &mut previous, capture)
                .with_context(|| format!("position {}, block {layer}", self.tokens.len() - 1))?;
            if capture && layer > 0 {
                layers.push(previous);
            }
            previous = block;
        }
        let pre = previous.next_pre;
        let streams = if capture {
            let streams = previous.streams.clone();
            layers.push(previous);
            streams
        } else {
            previous.streams
        };
        Ok((streams, pre, layers))
    }

    fn step(&mut self, token: u32, capture: bool) -> Result<Step> {
        let (streams, pre, layers) = self.append(token, capture)?;
        let start = Instant::now();
        let prediction = head::predict(
            self.root,
            self.compute.0,
            self.tokens.clone(),
            &streams,
            pre,
        )?;
        self.stages.head_ms += ms(start);
        Ok(Step { prediction, layers })
    }
}

fn check_length(tokens: usize, limit: usize) -> Result<()> {
    ensure!(
        tokens > 0 && limit > 0 && tokens <= MAX_REPLAY && limit - 1 <= MAX_REPLAY - tokens,
        "expected at least one input and output token and at most {MAX_REPLAY} evaluated positions"
    );
    Ok(())
}

/// A fresh decoder owns all attention state. The optional diagnostic trace
/// captures only newly evaluated prediction steps, never the full prefix.
pub fn decode(root: &Path, prompt: Prompt<'_>, limit: usize, capture: bool) -> Result<Generation> {
    validate_prompt(&prompt, limit)?;
    generate(root, prompt, limit, capture, Compute::CPU)
}

/// Run the greedy loop with device attention, router logits and expert projections.
/// Replay restores KV on the CPU. Both the initial and subsequent logits
/// use the device, even when the caller requests just one prediction.
pub fn decode_wgpu(
    root: &Path,
    prompt: Prompt<'_>,
    limit: usize,
    capture: bool,
    dispatch_pause_ms: u16,
) -> Result<Generation> {
    decode_wgpu_with_cache(root, prompt, limit, capture, dispatch_pause_ms, None)
}

/// Cap weight retention in MiB. Zero streams every projection.
/// The device budget is still respected when a larger cap is provided.
pub fn decode_wgpu_with_cache(
    root: &Path,
    prompt: Prompt<'_>,
    limit: usize,
    capture: bool,
    dispatch_pause_ms: u16,
    weight_cache_mib: Option<u32>,
) -> Result<Generation> {
    validate_prompt(&prompt, limit)?;
    let repeat_blocks = match &prompt {
        Prompt::Tokens(ids) => ids.len() > 1 || limit > 1,
        Prompt::Replay(_) => limit > 2,
    };
    let mut dev = Device::new()?;
    *dev.weights.get_mut() = WeightCache::new(
        dev.gpu.memory_budget(),
        weight_cache_mib,
        limit > 1,
        repeat_blocks,
    );
    dev.dispatch_pause_ms = dispatch_pause_ms;
    generate(root, prompt, limit, capture, Compute(Some(&dev)))
}

fn validate_prompt(prompt: &Prompt<'_>, limit: usize) -> Result<()> {
    match prompt {
        Prompt::Tokens(ids) => {
            check_length(ids.len(), limit)?;
            ensure!(
                ids.iter().all(|&i| i < head::VOCAB as u32),
                "invalid token ID"
            );
            Ok(())
        }
        // The full length is checked when the first trace header is read.
        Prompt::Replay(_) => check_length(1, limit),
    }
}

fn generate(
    root: &Path,
    prompt: Prompt<'_>,
    limit: usize,
    capture: bool,
    compute: Compute<'_>,
) -> Result<Generation> {
    let start = Instant::now();
    let mut decoder = Decoder {
        stages: Stages::default(),
        readers: compute.0.map(prefetch::Readers::new).transpose()?,
        compute,
        root,
        cache: attention::Cache::new(),
        tokens: Vec::new(),
    };
    let mut step = match prompt {
        Prompt::Replay(path) => {
            let trace = BufReader::new(File::open(path)?);
            let prediction = if limit == 1 {
                // No subsequent query will consume the cache.
                head::read_and_predict(root, trace, compute.0, None)?
            } else {
                head::read_and_predict(
                    root,
                    trace,
                    compute.0,
                    Some(&mut |block| {
                        check_length(block.header.tokens.len(), limit)?;
                        decoder.restore(block)
                    }),
                )?
            };
            decoder.tokens.clone_from(&prediction.tokens);
            Step {
                prediction,
                layers: Vec::new(),
            }
        }
        Prompt::Tokens(ids) => {
            for &id in &ids[..ids.len() - 1] {
                decoder.append(id, false)?;
            }
            decoder.step(ids[ids.len() - 1], capture)?
        }
    };
    let mut result = Generation {
        tokens: decoder.tokens.clone(),
        generated: Vec::new(),
        steps: Vec::new(),
        wgpu: None,
        timing: Timing {
            first_prediction_ms: ms(start),
            ..Default::default()
        },
    };
    loop {
        let token = step.prediction.next_token as u32;
        result.generated.push(token);
        if capture {
            result.steps.push(step);
        }
        if token == EOS || result.generated.len() == limit {
            result.wgpu = compute.0.map(|dev| DeviceReport {
                adapter: dev.gpu.name().into(),
                dispatch_pause_ms: dev.dispatch_pause_ms,
                work: dev.work.get(),
                weights: dev.weights.borrow().stats,
            });
            let timing = &mut result.timing;
            timing.stages = decoder.stages;
            let total: f64 = timing.decode_ms.iter().sum();
            if total > 0. && compute.0.is_none_or(|dev| dev.dispatch_pause_ms == 0) {
                timing.decode_tokens_per_second =
                    Some(timing.decode_ms.len() as f64 * 1000. / total);
            }
            return Ok(result);
        }
        let start = Instant::now();
        step = decoder.step(token, capture)?;
        result.timing.decode_ms.push(ms(start));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_bias_selects_but_does_not_scale() -> Result<()> {
        let mut bias = [0.; 384];
        bias[77] = 2.;
        let (ids, p) = route(&[0.; 384], &bias)?;
        assert_eq!(ids, [77, 0, 1, 2, 3, 4]);
        assert!(p.iter().all(|&v| (v - 0.25).abs() < 1e-6));
        Ok(())
    }

    #[test]
    fn reject_bad_device_requests_before_opening_an_adapter() {
        for ids in [&[][..], &[head::VOCAB as u32]] {
            assert!(decode_wgpu(Path::new("."), Prompt::Tokens(ids), 2, false, 25).is_err());
        }
    }

    #[test]
    fn evaluated_positions_exclude_last_prediction() {
        assert!(check_length(MAX_REPLAY, 1).is_ok());
        assert!(check_length(MAX_REPLAY, 2).is_err());
        assert!(check_length(1, usize::MAX).is_err());
        assert!(check_length(0, 2).is_err());
        assert!(check_length(4, 0).is_err());
    }

    #[test]
    #[ignore = "CPU, requires the full DeepSeek replay, output and decode slices"]
    fn greedy_decode_from_ids() -> Result<()> {
        let output = decode(
            Path::new(super::super::DEFAULT_DIR),
            Prompt::Tokens(&super::super::REPLAY),
            2,
            true,
        )?;
        assert_eq!(output.generated, [513, 14980]);
        assert_eq!(output.steps.len(), 2);
        assert_eq!(output.steps[0].layers.len(), BLOCKS);
        assert_eq!(output.steps[1].layers.len(), BLOCKS);
        assert_eq!(output.steps[1].prediction.tokens, [0, 19923, 2058, 3, 513]);
        Ok(())
    }
}
