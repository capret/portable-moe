//! Each layer owns a local window. Only KV owners store compressed rows.
//! Only the current query's position list is needed during decode.
use super::super::{
    BLOCKS, WIDTH, WINDOW,
    compression::{self as c, HEAD, INDEX_HEAD, PairInput},
    device::{Device, RoutedInput},
    math::{Rotary, bf, exp32, norm, quantize},
    shared,
    weights::Weights,
};
use super::{Compute, resident::History};
use anyhow::{Result, ensure};
use std::collections::VecDeque;

#[derive(Default)]
struct Compressed {
    resident: Option<History>,
    rows: Vec<Vec<f32>>,
    keys: Vec<Vec<f32>>,
    pending: Option<PairInput>,
    candidates: Vec<u32>,
    selected: Vec<u32>,
}

impl Compressed {
    fn len(&self) -> usize {
        self.resident.as_ref().map_or(self.rows.len(), |h| h.len)
    }

    fn append(
        &mut self,
        compute: Compute<'_>,
        target: Compute<'_>,
        w: &Weights<'_>,
        x: &[f32],
        rope: &Rotary,
        pos: usize,
    ) -> Result<()> {
        let needs_pair = shared::ratio(w.layer) == 2;
        let (values, logits) = if needs_pair && let Some(dev) = compute.0 {
            let mut values = dev.compressor_projections(w, x)?;
            let logits = values.split_off(HEAD);
            (values, logits)
        } else {
            let values = compute.dense(w, "attn.compressor.wkv.weight", x, HEAD)?;
            let logits = if needs_pair {
                compute.dense(w, "attn.compressor.wgate.weight", x, HEAD)?
            } else {
                Vec::new()
            };
            (values, logits)
        };
        let (values, first) = if needs_pair {
            let pair = PairInput { values, logits };
            let Some(previous) = self.pending.take() else {
                self.pending = Some(pair);
                return Ok(());
            };
            (previous.pool(pair), pos - 1)
        } else {
            (values.into_iter().map(bf).collect(), pos)
        };
        let (mut latent, mut key) = if let Some(dev) = compute.0 {
            dev.compressed_pair(w, &values, rope, first)?
        } else {
            let mut latent = norm(&values, &w.norm("attn.compressor.norm.weight", HEAD)?);
            let key: Vec<_> = compute
                .dense(w, "attn.indexer.wk.weight", &latent, INDEX_HEAD)?
                .into_iter()
                .map(bf)
                .collect();
            let mut key = norm(&key, &w.norm("attn.indexer.k_norm.weight", INDEX_HEAD)?);
            rope.rotate::<HEAD>(&mut latent, first, false);
            rope.rotate::<INDEX_HEAD>(&mut key, first, false);
            (latent, key)
        };
        c::quantize_index(&mut key);
        let packed = c::pack_latent(&mut latent);
        if let Some(dev) = target.0 {
            if self.resident.is_none() {
                self.resident = Some(History::new(dev, w.layer)?);
            }
            self.resident.as_mut().unwrap().push(dev, &packed, &key)?;
        } else {
            self.keys.push(key);
            self.rows.push(latent);
        }
        Ok(())
    }

    fn select(
        &mut self,
        compute: Compute<'_>,
        w: &Weights<'_>,
        x: &[f32],
        query: &[f32],
        rope: &Rotary,
        pos: usize,
    ) -> Result<()> {
        // The sorted top-k is the entire prefix until the 513th row.
        if self.len() <= c::TOPK {
            self.selected = (0..self.len() as u32).collect();
            return Ok(());
        }
        let mut q = compute.packed(w, "attn.indexer.wq_b", query, 32 * INDEX_HEAD, 1, false)?;
        if let Some(dev) = compute.0 {
            q = dev.rotate_aux(&q, INDEX_HEAD, rope, pos)?;
        } else {
            rope.rotate::<INDEX_HEAD>(&mut q, pos, false);
        }
        c::quantize_index(&mut q);
        let weights = compute.dense(w, "attn.indexer.weights_proj.weight", x, 32)?;
        let scores: Vec<_> = if let (Some(dev), Some(history)) = (compute.0, &self.resident) {
            history.scores(dev, q, &weights)?
        } else {
            self.keys
                .iter()
                .map(|k| {
                    let s = q
                        .chunks_exact(INDEX_HEAD)
                        .zip(&weights)
                        .map(|(head, &weight)| {
                            let product = head.iter().zip(k).map(|(&a, &b)| a * b).sum::<f32>();
                            bf(bf(product).max(0.) * (bf(weight) / 64.))
                        })
                        .sum::<f32>();
                    bf(s)
                })
                .collect()
        };
        self.selected = if w.layer > shared::CANDIDATE_SOURCE {
            c::select_candidates(&scores, &self.candidates)?
        } else {
            if w.layer == shared::CANDIDATE_SOURCE {
                self.candidates = c::candidate_blocks(&scores);
            }
            c::select(&scores)
        };
        Ok(())
    }
}

#[derive(Default)]
struct Layer {
    seen: usize,
    ring: Option<wgpu::Buffer>,
    window: VecDeque<Vec<f32>>,
    compressed: Compressed,
}

impl Layer {
    fn push(&mut self, kv: Vec<f32>) {
        if self.window.len() == WINDOW {
            self.window.pop_front();
        }
        self.window.push_back(kv);
        self.seen += 1;
    }
}

pub(super) struct Cache([Layer; BLOCKS]);

impl Cache {
    pub(super) fn new() -> Self {
        Self(std::array::from_fn(|_| Layer::default()))
    }

    // The host needs the normalized input at KV owners and the latent
    // only for sparse index refreshes. Every other block stays on-device.
    pub(super) fn device_layer(
        &mut self,
        dev: &Device,
        w: &Weights<'_>,
        input: (&mut Vec<f32>, [f32; 4]),
        pos: usize,
        capture: bool,
    ) -> Result<RoutedInput> {
        let owner = shared::source_for(w.layer)?;
        let rope = Rotary::new(owner.is_some());
        let refresh = shared::index_for(w.layer)? == Some(w.layer);
        let source = owner == Some(w.layer);
        let sparse =
            refresh && owner.is_some_and(|layer| (pos + 1) / shared::ratio(layer) > c::TOPK);
        let state = &mut self.0[w.layer];
        ensure!(
            state.seen == pos,
            "out of order attention at block {}",
            w.layer
        );
        if state.ring.is_none() {
            state.ring = Some(dev.local_window(&w.floats("attn.attn_sink", 64)?)?);
        }
        let (a, x, latent) = dev.prepare_attention(
            w,
            input,
            state.ring.as_ref().unwrap(),
            pos,
            &rope,
            (source || sparse, sparse),
        )?;
        state.seen += 1;
        let compute = Compute(Some(dev));
        if let Some(layer) = owner {
            let history = &mut self.0[layer].compressed;
            if source {
                history.append(compute, compute, w, &x, &rope, pos)?;
            }
            ensure!(
                history.len() == (pos + 1) / shared::ratio(layer),
                "incomplete compressed prefix"
            );
            if refresh && (source || sparse) {
                history.select(compute, w, &x, &latent, &rope, pos)?;
                if let Some(resident) = &mut history.resident {
                    resident.publish(dev, &history.selected)?;
                }
            }
        }
        let selection = owner
            .and_then(|layer| self.0[layer].compressed.resident.as_ref())
            .map(History::selection);
        dev.finish_attention(
            w,
            &a,
            self.0[w.layer].ring.as_ref().unwrap(),
            pos,
            &rope,
            (selection, capture),
        )
    }

    // A trace already has the output streams. Recover only the keys and
    // values required by future positions, without evaluating old queries.
    pub(super) fn append(
        &mut self,
        target: Compute<'_>,
        w: &Weights<'_>,
        embedding: &[f32],
        pos: usize,
        restore: bool,
    ) -> Result<Vec<f32>> {
        let compute = if restore { Compute::CPU } else { target };
        let owner = shared::source_for(w.layer)?;
        let rope = Rotary::new(owner.is_some());
        let state = &mut self.0[w.layer];
        ensure!(
            state.seen == pos,
            "out of order attention at block {}",
            w.layer
        );
        let x = norm(embedding, &w.norm("attn_norm.weight", WIDTH)?);
        let mut input = x.clone();
        quantize(&mut input);
        let kv = compute.packed(w, "attn.wkv", &input, HEAD, 1, false)?;
        let mut kv = norm(&kv, &w.norm("attn.kv_norm.weight", HEAD)?);
        rope.rotate::<HEAD>(&mut kv, pos, false);
        quantize(&mut kv);
        if let Some(dev) = target.0 {
            if state.ring.is_none() {
                state.ring = Some(dev.local_window(&w.floats("attn.attn_sink", 64)?)?);
            }
            dev.gpu.queue.write_buffer(
                state.ring.as_ref().unwrap(),
                ((pos % WINDOW) * HEAD * 4) as u64,
                bytemuck::cast_slice(&kv),
            );
            state.seen += 1;
        } else {
            state.push(kv);
        }
        if owner == Some(w.layer) {
            state
                .compressed
                .append(compute, target, w, &x, &rope, pos)?;
        }
        if restore {
            return Ok(Vec::new());
        }

        let latent = compute.packed(w, "attn.wq_a", &input, 1280, 1, false)?;
        let mut latent = norm(&latent, &w.norm("attn.q_norm.weight", 1280)?);
        quantize(&mut latent);
        let mut q = compute.packed(w, "attn.wq_b", &latent, 64 * HEAD, 1, false)?;
        rope.rotate::<HEAD>(&mut q, pos, false);
        if let Some(source) = owner {
            let history = &mut self.0[source].compressed;
            ensure!(
                history.len() == (pos + 1) / shared::ratio(source),
                "incomplete compressed prefix"
            );
            if shared::index_for(w.layer)? == Some(w.layer) {
                history.select(compute, w, &x, &latent, &rope, pos)?;
            }
        }
        let mut values = {
            let mut rows: Vec<_> = self.0[w.layer].window.iter().map(Vec::as_slice).collect();
            if let Some(source) = owner {
                let history = &self.0[source].compressed;
                rows.extend(
                    history
                        .selected
                        .iter()
                        .map(|&i| history.rows[i as usize].as_slice()),
                );
            }
            attend(&q, &rows, &w.floats("attn.attn_sink", 64)?)
        };
        rope.rotate::<HEAD>(&mut values, pos, true);
        quantize(&mut values);
        let mut grouped = compute.packed(w, "attn.wo_a", &values, 8192, 8, false)?;
        quantize(&mut grouped);
        compute.packed(w, "attn.wo_b", &grouped, WIDTH, 1, false)
    }
}

fn attend(q: &[f32], rows: &[&[f32]], sinks: &[f32]) -> Vec<f32> {
    let mut output = vec![0.; q.len()];
    let mut scores = vec![0.; rows.len()];
    for ((head, out), &sink) in q
        .chunks_exact(HEAD)
        .zip(output.chunks_exact_mut(HEAD))
        .zip(sinks)
    {
        for (&row, score) in rows.iter().zip(&mut scores) {
            let dot = head
                .iter()
                .zip(row)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>();
            *score = dot as f32 * (HEAD as f32).sqrt().recip();
        }
        let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for (score, &row) in scores.iter_mut().zip(rows) {
            *score = exp32(*score - peak);
            let p = bf(*score);
            for (v, &x) in out.iter_mut().zip(row) {
                *v += p * x;
            }
        }
        let denom = scores.chunks_mut(64).map(tile_sum).sum::<f32>() + exp32(sink - peak);
        for v in out {
            *v = bf(*v / denom);
        }
    }
    output
}

// Combine adjacent probabilities in a balanced tree. Carry the odd
// tail to the next level so trailing masked zeros cannot change a sum.
fn tile_sum(scores: &mut [f32]) -> f32 {
    let mut n = scores.len();
    while n > 1 {
        for i in 0..n / 2 {
            scores[i] = scores[2 * i] + scores[2 * i + 1];
        }
        if n % 2 == 1 {
            scores[n / 2] = scores[n - 1];
        }
        n = n.div_ceil(2);
    }
    scores[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_reduction_preserves_pairing_and_odd_tail() {
        let mut scores = [1., 0.25094682, 0.01861349, 0.01012248, 0., 0., 0., 0.];
        let expected = (scores[0] + scores[1]) + (scores[2] + scores[3]);
        for n in 4..=8 {
            let mut copy = scores;
            assert_eq!(tile_sum(&mut copy[..n]), expected);
        }
        scores[4] = 0.125;
        assert_eq!(tile_sum(&mut scores[..5]), expected + 0.125);
    }

    #[test]
    fn window_discards_only_the_oldest_and_keeps_exactly_128() {
        let mut layer = Layer::default();
        for i in 0..WINDOW + 3 {
            layer.push(vec![i as f32]);
        }
        assert_eq!(layer.window.len(), WINDOW);
        assert_eq!(layer.window[0], [3.]);
        assert_eq!(layer.window[WINDOW - 1], [(WINDOW + 2) as f32]);
        assert_eq!(layer.seen, WINDOW + 3);
    }

    #[test]
    fn sink_adds_one_denominator_term() {
        let a = [1.; HEAD];
        let b = [2.; HEAD];
        assert_eq!(attend(&[0.; HEAD], &[&a, &b], &[0.]), vec![1.; HEAD]);
    }
}
