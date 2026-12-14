//! Ratio-one and ratio-two compressors with a causal indexer.
//! An index key is derived before rotating or quantizing its source latent.
use super::{
    WIDTH,
    device::{Device, Matrix},
    math::{Rotary, bf, fp8, norm, project},
    shared,
    weights::Weights,
};
use crate::gpu::buffer::try_storage;
use anyhow::{Result, ensure};
use safetensors::Dtype;
use serde::Serialize;

pub const TOPK: usize = 512;
const CANDIDATE_SIZE: usize = 8;
const CANDIDATE_LIMIT: usize = 2048;
pub(super) const HEAD: usize = 512;
pub(super) const INDEX_HEAD: usize = 128;
const MAG: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
pub const PACKED_BYTES: usize = HEAD / 2 + HEAD / 16;

// Round to nearest, choosing the even E2M1 code at each boundary.
fn fp4(v: f32) -> u8 {
    let a = v.abs();
    let code = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5. {
        6
    } else {
        7
    };
    code | if v.is_sign_negative() { 8 } else { 0 }
}

pub(super) fn decode(v: u8) -> f32 {
    let a = MAG[(v & 7) as usize];
    if v & 8 == 0 { a } else { -a }
}

fn peak(block: &[f32]) -> f32 {
    block.iter().fold(0f32, |a, b| a.max(b.abs()))
}

fn e4_scale(max: f32) -> u8 {
    let s = (max / 6.).clamp(1. / 512., 448.);
    let exp = ((s.to_bits() >> 23) as i32 - 127).max(-6);
    let units = (s * 2f32.powi(3 - exp)).round_ties_even() as u8;
    // units=16 naturally carries into the next exponent.
    ((exp + 6) as u8) * 8 + units
}

pub(super) fn pack_latent(values: &mut [f32]) -> [u8; PACKED_BYTES] {
    debug_assert_eq!(values.len(), HEAD);
    let mut packed = [0u8; PACKED_BYTES];
    for (b, block) in values.chunks_exact_mut(16).enumerate() {
        let code = e4_scale(peak(block));
        packed[HEAD / 2 + b] = code;
        let scale = fp8(code);
        for (i, v) in block.iter_mut().enumerate() {
            let nibble = fp4(*v / scale);
            packed[b * 8 + i / 2] |= nibble << ((i % 2) * 4);
            // Keep a decoded copy for comparison with the independent reference.
            *v = decode(nibble) * scale;
        }
    }
    packed
}

pub(super) fn quantize_index(values: &mut [f32]) {
    for block in values.chunks_exact_mut(32) {
        let scale = 2f32.powi((peak(block) / 6.).max(f32::MIN_POSITIVE).log2().ceil() as i32);
        for v in block {
            *v = decode(fp4(*v / scale)) * scale;
        }
    }
}

fn top_positions(scores: &[f32], limit: usize) -> Vec<u32> {
    let mut ids: Vec<_> = (0..scores.len() as u32).collect();
    rank(scores, &mut ids, limit);
    ids
}

fn rank(scores: &[f32], ids: &mut Vec<u32>, limit: usize) {
    if ids.len() > limit {
        ids.select_nth_unstable_by(limit, |&a, &b| {
            scores[b as usize]
                .total_cmp(&scores[a as usize])
                .then(a.cmp(&b))
        });
        ids.truncate(limit);
        ids.sort_unstable();
    }
}

// Re-rank individual positions only within the source's retained groups.
// IDs remain relative to the KV buffer even when some groups were dropped.
pub(super) fn select_candidates(scores: &[f32], groups: &[u32]) -> Result<Vec<u32>> {
    let count = scores.len().div_ceil(CANDIDATE_SIZE);
    ensure!(
        groups.len() == count.min(CANDIDATE_LIMIT)
            && groups.windows(2).all(|w| w[0] < w[1])
            && groups
                .last()
                .is_some_and(|&last| last as usize + 1 == count),
        "invalid candidate groups"
    );
    if groups.len() == count {
        return Ok(select(scores));
    }
    let mut ids = Vec::with_capacity(groups.len() * CANDIDATE_SIZE);
    for &group in groups {
        let start = group as usize * CANDIDATE_SIZE;
        ids.extend((start..(start + CANDIDATE_SIZE).min(scores.len())).map(|i| i as u32));
    }
    rank(scores, &mut ids, TOPK);
    Ok(ids)
}

pub(super) fn select(scores: &[f32]) -> Vec<u32> {
    top_positions(scores, TOPK)
}

// Scores contain only the causal prefix. Store sorted block IDs instead
// of repeating a mask bit for every position. The final block is pinned
// even when only its first position is visible.
pub(super) fn candidate_blocks(scores: &[f32]) -> Vec<u32> {
    let mut maxima: Vec<_> = scores
        .chunks(CANDIDATE_SIZE)
        .map(|chunk| chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max))
        .collect();
    if let Some(last) = maxima.last_mut() {
        *last = f32::INFINITY;
    }
    top_positions(&maxima, CANDIDATE_LIMIT)
}

#[derive(Default, Serialize, PartialEq, Debug)]
pub struct Trace {
    pub compressed: Vec<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_keys: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_blocks: Option<Vec<Vec<u32>>>,
}

pub(super) struct PairInput {
    pub(super) values: Vec<f32>,
    pub(super) logits: Vec<f32>,
}

impl PairInput {
    pub(super) fn pool(self, other: Self) -> Vec<f32> {
        // Softmax across the two tokens independently for each channel.
        (0..HEAD)
            .map(|i| {
                let m = self.logits[i].max(other.logits[i]);
                let a = (self.logits[i] - m).exp();
                let b = (other.logits[i] - m).exp();
                bf(self.values[i] * (a / (a + b)) + other.values[i] * (b / (a + b)))
            })
            .collect()
    }
}

#[derive(Default, Serialize, PartialEq, Debug)]
pub struct IndexTrace {
    pub indices: Vec<Vec<u32>>,
    pub index_scores: Vec<Vec<f32>>,
}

pub struct Indexer {
    query: Matrix,
    weights: Matrix,
    pub trace: IndexTrace,
}

impl Indexer {
    pub fn load(dev: &Device, w: &Weights<'_>) -> Result<Self> {
        Ok(Self {
            query: w.packed(dev, "attn.indexer.wq_b", [32 * INDEX_HEAD, 1280], false)?,
            weights: w.unscaled(
                dev,
                "attn.indexer.weights_proj.weight",
                [32, WIDTH],
                Dtype::BF16,
            )?,
            trace: IndexTrace::default(),
        })
    }

    fn scores(
        &self,
        dev: &Device,
        rope: &Rotary,
        x: &[f32],
        qr: &[f32],
        keys: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<f32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut q = project(dev, &self.query, qr)?;
        rope.rotate::<INDEX_HEAD>(&mut q, self.trace.indices.len(), false);
        quantize_index(&mut q);
        q.extend(project(dev, &self.weights, x)?.into_iter().map(|v| v / 64.));
        dev.index_scores(&q, keys, count)
    }

    pub fn refresh(
        &mut self,
        dev: &Device,
        cache: &mut shared::Cache,
        rope: &Rotary,
        x: &[f32],
        qr: &[f32],
    ) -> Result<()> {
        let pos = self.trace.indices.len();
        let (keys, groups) = cache.refresh_inputs(pos)?;
        let scores = self.scores(dev, rope, x, qr, keys, pos + 1)?;
        let ids = select_candidates(&scores, groups)?;
        cache.publish(dev, pos, None, &ids)?;
        self.trace.index_scores.push(scores);
        self.trace.indices.push(ids);
        Ok(())
    }
}

pub struct Compressor {
    values: Matrix,
    gate: Option<Matrix>,
    norm: Vec<f32>,
    pub indexer: Indexer,
    key: Matrix,
    key_norm: Vec<f32>,
    keys: wgpu::Buffer,
    pending: Option<PairInput>,
    pub trace: Trace,
}

impl Compressor {
    pub fn load(dev: &Device, w: &Weights<'_>, tokens: usize) -> Result<Self> {
        let ratio = shared::ratio(w.layer);
        let dense = |name, shape| w.unscaled(dev, name, shape, Dtype::BF16);
        Ok(Self {
            values: dense("attn.compressor.wkv.weight", [HEAD, WIDTH])?,
            gate: (ratio == 2)
                .then(|| dense("attn.compressor.wgate.weight", [HEAD, WIDTH]))
                .transpose()?,
            norm: w.norm("attn.compressor.norm.weight", HEAD)?,
            indexer: Indexer::load(dev, w)?,
            key: dense("attn.indexer.wk.weight", [INDEX_HEAD, HEAD])?,
            key_norm: w.norm("attn.indexer.k_norm.weight", INDEX_HEAD)?,
            keys: try_storage(
                &dev.gpu.raw_device,
                "DeepSeek index keys",
                (tokens / ratio).max(1) * INDEX_HEAD * 4,
            )?,
            pending: None,
            trace: Trace {
                candidate_blocks: (w.layer == shared::CANDIDATE_SOURCE).then(Vec::new),
                index_keys: (w.layer == shared::CANDIDATE_SOURCE).then(Vec::new),
                compressed: Vec::new(),
            },
        })
    }

    pub fn finish(self, cache: &mut shared::Cache) -> Result<(Trace, IndexTrace)> {
        if let Some(candidates) = &self.trace.candidate_blocks {
            // Transfer ownership of the existing GPU buffer. The host
            // trace of keys is only for independent numerical validation.
            cache.retain_index(self.keys, candidates)?;
        }
        Ok((self.trace, self.indexer.trace))
    }

    pub fn step(
        &mut self,
        dev: &Device,
        cache: &mut shared::Cache,
        rope: &Rotary,
        x: &[f32],
        qr: &[f32],
    ) -> Result<()> {
        let pos = self.indexer.trace.indices.len();
        let completed = if let Some(gate) = &self.gate {
            let current = PairInput {
                values: dev.project(&self.values, x)?,
                logits: dev.project(gate, x)?,
            };
            if let Some(first) = self.pending.take() {
                Some((first.pool(current), pos - 1))
            } else {
                self.pending = Some(current);
                None
            }
        } else {
            // Ratio one rounds wkv to BF16 without a pooling gate.
            Some((project(dev, &self.values, x)?, pos))
        };
        let packed = if let Some((values, first_pos)) = completed {
            let id = self.trace.compressed.len();
            let mut latent = norm(&values, &self.norm);
            let mut key = norm(&project(dev, &self.key, &latent)?, &self.key_norm);
            rope.rotate::<INDEX_HEAD>(&mut key, first_pos, false);
            quantize_index(&mut key);
            dev.gpu.queue.write_buffer(
                &self.keys,
                (id * INDEX_HEAD * 4) as u64,
                bytemuck::cast_slice(&key),
            );
            if let Some(keys) = &mut self.trace.index_keys {
                keys.push(key);
            }
            rope.rotate::<HEAD>(&mut latent, first_pos, false);
            let packed = pack_latent(&mut latent);
            self.trace.compressed.push(latent);
            Some(packed)
        } else {
            None
        };
        let count = self.trace.compressed.len();
        let scores = self.indexer.scores(dev, rope, x, qr, &self.keys, count)?;
        // Only later indexers are filtered by the candidates. This
        // source chooses its own top positions from the full prefix.
        if let Some(candidates) = &mut self.trace.candidate_blocks {
            candidates.push(candidate_blocks(&scores));
        }
        let ids = select(&scores);
        cache.publish(dev, pos, packed.as_ref(), &ids)?;
        self.indexer.trace.index_scores.push(scores);
        self.indexer.trace.indices.push(ids);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek::WINDOW;

    #[test]
    fn scales_and_nibbles_match_e4m3_and_e2m1() {
        for code in 1..=126 {
            assert_eq!(e4_scale(fp8(code) * 6.), code);
        }
        assert_eq!(e4_scale(0.), 1);
        for (i, &mag) in MAG.iter().enumerate() {
            assert_eq!(fp4(-mag), 8 + i as u8);
            if i > 0 {
                assert_eq!(fp4((MAG[i - 1] + mag) / 2.), (i & !1) as u8);
            }
        }
        let mut row = [0.; HEAD];
        row[..4].copy_from_slice(&[6., -3., 2., -0.5]);
        let packed = pack_latent(&mut row);
        assert_eq!(&packed[..2], &[0xd7, 0x94]);
        assert_eq!(packed[HEAD / 2], 0x38);
        assert_eq!(packed[HEAD / 2 + 1], 1);
        assert_eq!(packed.len(), 288);
    }

    #[test]
    fn pool_normalizes_each_channel_separately() {
        let first = PairInput {
            values: vec![2.; HEAD],
            logits: vec![2000.; HEAD],
        };
        let mut second = PairInput {
            values: vec![-4.; HEAD],
            logits: vec![2000.; HEAD],
        };
        second.logits[1] += 100.;
        second.logits[2] -= 100.;
        assert_eq!(&first.pool(second)[..3], &[-1., -4., 2.]);
    }

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_shared_history_keeps_per_token_indices() -> Result<()> {
        let dev = Device::new()?;
        let mut history = shared::Cache::new(&dev, 4, 2)?;
        let a = pack_latent(&mut [3.; HEAD]);
        let b = pack_latent(&mut [-6.; HEAD]);
        assert!(history.selection(0).is_err());
        history.publish(&dev, 0, None, &[])?;
        assert!(history.publish(&dev, 0, None, &[]).is_err());
        history.publish(&dev, 1, Some(&a), &[0])?;
        history.publish(&dev, 2, None, &[0])?;
        history.publish(&dev, 3, Some(&b), &[0, 1])?;

        // Read in reverse order after both rows have been written. Each
        // consumer uses its own local value and a unit sink contribution.
        let q = vec![0.; 64 * HEAD];
        let snapshot = history.uploaded_bytes();
        for layer in 3..=7 {
            let local = dev.local_window(&[0.; 64])?;
            let value = layer as f32;
            dev.gpu
                .queue
                .write_buffer(&local, 0, bytemuck::cast_slice(&[value; HEAD]));
            for pos in (0..4).rev() {
                let expected = match pos {
                    0 => value / 2.,
                    1 | 2 => (value + 3.) / 3.,
                    _ => (value - 3.) / 4.,
                };
                let out = dev.attend(&q, &local, 1, Some(history.selection(pos)?))?;
                assert!(out.iter().all(|v| *v == bf(expected)));
            }
        }
        assert_eq!(history.report(snapshot)?.uploaded_bytes, 0);

        // The second group binds the same buffer. Its first pair must
        // replace both the first group's values and its visibility.
        let original = history.selection(3)?.buffer.clone();
        assert!(history.for_consumer(8, 4).is_err());
        assert!(history.restart(&dev, 8, 3).is_err());
        history.restart(&dev, 8, 4)?;
        assert!(history.selection(0).is_err());
        assert!(history.for_consumer(8, 4).is_err());
        history.publish(&dev, 0, None, &[])?;
        history.publish(&dev, 1, Some(&b), &[0])?;
        assert!(history.selection(2).is_err());
        let local = dev.local_window(&[0.; 64])?;
        let selection = history.selection(1)?;
        assert_eq!(selection.buffer, &original);
        let out = dev.attend(&q, &local, 1, Some(selection))?;
        assert!(out.iter().all(|v| *v == -2.));
        history.publish(&dev, 2, None, &[0])?;
        history.publish(&dev, 3, Some(&a), &[0, 1])?;
        assert!(history.for_consumer(2, 4).is_err());
        let info = history.for_consumer(8, 4)?.report(0)?;
        assert_eq!((info.source_layer, info.uploaded_bytes), (8, 592));
        Ok(())
    }

    #[test]
    fn candidates_use_the_maximum_and_pin_only_the_latest_block() {
        assert!(candidate_blocks(&[]).is_empty());
        assert_eq!(candidate_blocks(&[-1.; 8]), [0]);
        assert_eq!(candidate_blocks(&[-1.; 9]), [0, 1]);
        let mut scores = vec![-1.; CANDIDATE_SIZE * (CANDIDATE_LIMIT + 2)];
        // Two omissions. Tied blocks are ordered by ascending ID.
        scores[7] = 1.;
        scores[8..16].fill(-2.);
        scores.last_chunk_mut::<8>().unwrap().fill(-3.);
        let ids = candidate_blocks(&scores);
        assert_eq!(ids.len(), CANDIDATE_LIMIT);
        assert_eq!(&ids[..2], &[0, 2]);
        assert_eq!(&ids[ids.len() - 2..], &[2047, 2049]);
    }

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_candidate_selection_past_limit() -> Result<()> {
        let dev = Device::new()?;
        let n = CANDIDATE_LIMIT * CANDIDATE_SIZE + 1;
        let mut keys = vec![0f32; n * INDEX_HEAD];
        for i in 8..n - 1 {
            keys[i * INDEX_HEAD] = if i < 16 { 1. } else { 2. };
        }
        // A high last element puts the first block above the second by
        // maximum but below it by mean. The newest partial block scores zero.
        keys[7 * INDEX_HEAD] = 4.;
        // A new query prefers the excluded group. The newest partial
        // group should win once we restrict the selection to candidates.
        for i in 8..16 {
            keys[i * INDEX_HEAD + 1] = 6.;
        }
        keys[(n - 1) * INDEX_HEAD + 1] = 5.;
        let mut q = vec![0.; 32 * INDEX_HEAD + 32];
        q[0] = 1.;
        q[32 * INDEX_HEAD] = 1.;
        let k = dev.upload("candidate keys", bytemuck::cast_slice(&keys))?;
        let scores = dev.index_scores(&q, &k, n)?;
        let candidates = candidate_blocks(&scores);
        assert_eq!(
            candidates,
            (0..=2048).filter(|&i| i != 1).collect::<Vec<_>>()
        );
        let direct = select(&scores);
        assert_eq!(direct.len(), TOPK);
        assert_eq!(direct[0], 7);
        assert!(!direct.contains(&(n as u32 - 1)));
        q[0] = 0.;
        q[1] = 1.;
        let refreshed = dev.index_scores(&q, &k, n)?;
        assert!(select(&refreshed).contains(&8));
        let picked = select_candidates(&refreshed, &candidates)?;
        assert_eq!(picked.len(), TOPK);
        assert!(picked.iter().all(|id| !(8..16).contains(id)));
        assert_eq!(picked.last(), Some(&(n as u32 - 1)));
        assert!(select_candidates(&refreshed, &candidates[..2047]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_attention_division_bf16_tie() -> Result<()> {
        // A real quotient from block 39, head 8. One visible row and a
        // sink recreate the same numerator and denominator as 16 rows.
        let dev = Device::new()?;
        let sink = f32::from_bits(0xbf3b8775);
        let denom = 1. + super::super::math::exp32(sink);
        assert_eq!(denom.to_bits(), 0x3fbd8734);
        let kv = dev.local_window(&[sink; 64])?;
        let mut row = [0.; HEAD];
        for (i, v) in row.iter_mut().enumerate() {
            let n = f32::from_bits(0x3e9f8b50 + (i as u32 % 5) - 2);
            *v = if i % 2 == 0 { -n } else { n };
        }
        assert_ne!(bf(row[2] / denom), bf(row[2] * denom.recip()));
        dev.gpu
            .queue
            .write_buffer(&kv, 0, bytemuck::cast_slice(&row));
        let out = dev.attend(&vec![0.; 64 * HEAD], &kv, 1, None)?;
        let expected = row.map(|n| bf(n / denom));
        assert!(out.chunks_exact(HEAD).all(|y| y == expected));
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_attention_sink_bf16_tie() -> Result<()> {
        // Two scores from block 28 put the normalized value exactly halfway
        // between BF16 neighbors. One extra ulp on the sink breaks the tie.
        let dev = Device::new()?;
        let kv = dev.local_window(&[-0.13951997; 64])?;
        let mut rows = vec![0f32; 2 * HEAD];
        rows[..3].fill(1.);
        rows[HEAD + 3..HEAD + 6].fill(1.);
        rows[6] = 0.25;
        rows[HEAD + 6] = -1.125;
        dev.gpu
            .queue
            .write_buffer(&kv, 0, bytemuck::cast_slice(&rows));
        let mut queries = vec![0.; 64 * HEAD];
        for row in queries.chunks_exact_mut(HEAD) {
            row[..6].copy_from_slice(&[
                50.5,
                157. / 16384.,
                -3. / 131072.,
                -9.9375,
                185. / 8192.,
                3. / 262144.,
            ]);
        }
        let out = dev.attend(&queries, &kv, 2, None)?;
        assert!(out.chunks_exact(HEAD).all(|row| row[6] == 0.1484375));
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_attention_cancellation() -> Result<()> {
        let dev = Device::new()?;
        let kv = dev.local_window(&[0.; 64])?;
        dev.gpu
            .queue
            .write_buffer(&kv, 0, bytemuck::cast_slice(&[1f32; HEAD]));
        let mut queries = vec![0.; 64 * HEAD];
        for row in queries.chunks_exact_mut(HEAD) {
            row[0] = 2f32.powi(30);
            row[16] = 16.;
            row[32] = -row[0];
        }
        let out = dev.attend(&queries, &kv, 1, None)?;
        let expected = bf(1. / (1. + (-16. / (HEAD as f32).sqrt()).exp()));
        assert!(out.iter().all(|v| *v == expected));
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_ratio_one_consumers_reuse_final_selections() -> Result<()> {
        let dev = Device::new()?;
        let n = TOPK + 1;
        let mut cache = shared::Cache::new(&dev, n, shared::CANDIDATE_SOURCE)?;
        let ids: Vec<u32> = (0..n as u32).collect();
        let first = pack_latent(&mut [-6.; HEAD]);
        let rest = pack_latent(&mut [3.; HEAD]);
        // The last selection excludes only position zero. All candidates
        // survive at this length, so attending to every candidate is wrong.
        for pos in 0..n {
            let row = if pos == 0 { &first } else { &rest };
            let end = pos + 1;
            cache.publish(&dev, pos, Some(row), &ids[end.saturating_sub(TOPK)..end])?;
        }
        let q = vec![0.; 64 * HEAD];
        let snapshot = cache.uploaded_bytes();
        for layer in 21..=23 {
            let source = shared::source_for(layer)?.unwrap();
            let cache = cache.for_consumer(source, n)?;
            let kv = dev.local_window(&[0.; 64])?;
            let local = layer as f32;
            dev.gpu
                .queue
                .write_buffer(&kv, 0, bytemuck::cast_slice(&[local; HEAD]));
            // Read in reverse order. The local row and the sink each
            // contribute one unit to the denominator.
            for (pos, expected) in [
                (TOPK, (local + 3. * TOPK as f32) / (2 + TOPK) as f32),
                (1, (local - 3.) / 4.),
                (0, (local - 6.) / 3.),
            ] {
                let y = dev.attend(&q, &kv, 1, Some(cache.selection(pos)?))?;
                assert!(y.iter().all(|&v| v == bf(expected)));
            }
            assert_eq!(cache.report(snapshot)?.uploaded_bytes, 0);
        }
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_refresh_replaces_only_sparse_indices() -> Result<()> {
        let dev = Device::new()?;
        let n = TOPK + 1;
        let mut cache = shared::Cache::new(&dev, n, shared::CANDIDATE_SOURCE)?;
        let ids: Vec<u32> = (0..n as u32).collect();
        let first = pack_latent(&mut [6.; HEAD]);
        let rest = pack_latent(&mut [0.; HEAD]);
        let mut candidates = Vec::new();
        for pos in 0..n {
            let row = if pos == 0 { &first } else { &rest };
            cache.publish(&dev, pos, Some(row), &ids[..TOPK.min(pos + 1)])?;
            candidates.push(candidate_blocks(&vec![0.; pos + 1]));
        }
        let keys = dev.upload(
            "retained keys",
            bytemuck::cast_slice(&vec![1f32; n * INDEX_HEAD]),
        )?;
        let original = cache.selection(TOPK)?.buffer.clone();
        let q = vec![0.; 64 * HEAD];
        let kv = dev.local_window(&[0.; 64])?;
        let before = dev.attend(&q, &kv, 1, Some(cache.selection(TOPK)?))?;
        assert!(before.iter().all(|v| *v > 0.));
        assert!(cache.begin_refresh(24, n).is_err());
        cache.retain_index(keys.clone(), &candidates)?;
        assert!(cache.begin_refresh(25, n).is_err());
        assert!(cache.begin_refresh(24, n - 1).is_err());
        cache.begin_refresh(24, n)?;
        assert!(cache.selection(0).is_err());
        assert!(cache.publish(&dev, 0, Some(&first), &[0]).is_err());
        assert!(cache.begin_refresh(28, n).is_err());
        for (pos, expected) in candidates.iter().enumerate() {
            let (buffer, groups) = cache.refresh_inputs(pos)?;
            assert_eq!(buffer, &keys);
            assert_eq!(groups, expected);
            // Only position 512 can change. Every earlier query fits.
            let end = pos + 1;
            cache.publish(&dev, pos, None, &ids[end.saturating_sub(TOPK)..end])?;
        }
        assert!(cache.for_consumer(20, n).is_err());
        let updated = cache.for_consumer(24, n)?;
        assert_eq!(updated.selection(TOPK)?.buffer, &original);
        assert_eq!(updated.report(0)?.uploaded_bytes, TOPK * 4);
        let after = dev.attend(&q, &kv, 1, Some(updated.selection(TOPK)?))?;
        assert!(after.iter().all(|v| *v == 0.));
        let early = dev.attend(&q, &kv, 1, Some(updated.selection(0)?))?;
        assert!(early.iter().all(|v| *v == 2.));
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan"]
    fn deepseek_sparse_selection_and_tiled_softmax() -> Result<()> {
        // Only index 0 should be excluded. Every real index head has
        // a positive first coordinate and its own scalar weight.
        let dev = Device::new()?;
        let n = TOPK + 1;
        let mut keys = vec![0f32; n * INDEX_HEAD];
        let mut q = vec![0.; 32 * INDEX_HEAD + 32];
        for i in 0..n {
            keys[i * INDEX_HEAD] = if i == 0 { -1. } else { 1. };
        }
        for h in 0..32 {
            q[h * INDEX_HEAD] = 1.;
            q[32 * INDEX_HEAD + h] = 1. / 32.;
        }
        let k = dev.upload("index test", bytemuck::cast_slice(&keys))?;
        let scores = dev.index_scores(&q, &k, n)?;
        assert_eq!(scores[0], 0.);
        assert!(scores[1..].iter().all(|&x| x == 1.));
        let ids = select(&scores);
        assert_eq!(ids, (1..=TOPK as u32).collect::<Vec<_>>());

        let mut history = shared::Cache::new(&dev, n * 2, 2)?;
        let all: Vec<u32> = (0..TOPK as u32).collect();
        for pos in 0..2 * n {
            let visible = pos.div_ceil(2);
            let row = (pos % 2 == 1).then(|| {
                let mut latent = [if pos == 1 { -1000. } else { 3. }; HEAD];
                pack_latent(&mut latent)
            });
            let selected = if visible > TOPK {
                &ids[..]
            } else {
                &all[..visible]
            };
            history.publish(&dev, pos, row.as_ref(), selected)?;
        }
        let kv = dev.local_window(&[0.; 64])?;
        dev.gpu
            .queue
            .write_buffer(&kv, 0, bytemuck::cast_slice(&vec![1f32; WINDOW * HEAD]));
        let mut queries = vec![0f32; 64 * HEAD];
        for row in queries.chunks_exact_mut(HEAD) {
            row[0] = (HEAD as f32).sqrt();
        }
        // The peak is in the third tile. Use it for earlier rows too,
        // counting the sink only once.
        let out = dev.attend(&queries, &kv, WINDOW, Some(history.selection(2 * n - 1)?))?;
        let old = WINDOW as f32 * (-2f32).exp();
        let expected = bf((old + 3. * TOPK as f32) / (old + TOPK as f32 + (-3f32).exp()));
        assert!(out.iter().all(|v| *v == expected));
        Ok(())
    }
}
