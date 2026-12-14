//! Ratio-two compressor and indexer for the shared source layer.
//! An index key is derived before rotating or quantizing its source latent.
use super::{
    WIDTH,
    device::{Device, Matrix},
    math::{Rotary, bf, fp8, norm, project},
    shared,
    weights::Weights,
};
use crate::gpu::buffer::try_storage;
use anyhow::Result;
use safetensors::Dtype;
use serde::Serialize;

pub const TOPK: usize = 512;
const HEAD: usize = 512;
const INDEX_HEAD: usize = 128;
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

fn decode(v: u8) -> f32 {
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

fn pack_latent(values: &mut [f32]) -> [u8; PACKED_BYTES] {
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

fn quantize_index(values: &mut [f32]) {
    for block in values.chunks_exact_mut(32) {
        let scale = 2f32.powi((peak(block) / 6.).max(f32::MIN_POSITIVE).log2().ceil() as i32);
        for v in block {
            *v = decode(fp4(*v / scale)) * scale;
        }
    }
}

fn select(scores: &[f32]) -> Vec<u32> {
    let mut ids: Vec<_> = (0..scores.len() as u32).collect();
    if ids.len() > TOPK {
        ids.select_nth_unstable_by(TOPK, |&a, &b| {
            scores[b as usize]
                .total_cmp(&scores[a as usize])
                .then(a.cmp(&b))
        });
        ids.truncate(TOPK);
        ids.sort_unstable();
    }
    ids
}

#[derive(Default, Serialize, PartialEq, Debug)]
pub struct Trace {
    pub compressed: Vec<Vec<f32>>,
    pub indices: Vec<Vec<u32>>,
    pub index_scores: Vec<Vec<f32>>,
}

struct PairInput {
    values: Vec<f32>,
    logits: Vec<f32>,
}

impl PairInput {
    fn pool(self, other: Self) -> Vec<f32> {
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

pub struct Compressor {
    values: Matrix,
    gate: Matrix,
    norm: Vec<f32>,
    query: Matrix,
    key: Matrix,
    key_norm: Vec<f32>,
    weights: Matrix,
    keys: wgpu::Buffer,
    pending: Option<PairInput>,
    pub trace: Trace,
}

impl Compressor {
    pub fn load(dev: &Device, w: &Weights<'_>, tokens: usize) -> Result<Self> {
        let dense = |name, shape| w.unscaled(dev, name, shape, Dtype::BF16);
        Ok(Self {
            values: dense("attn.compressor.wkv.weight", [HEAD, WIDTH])?,
            gate: dense("attn.compressor.wgate.weight", [HEAD, WIDTH])?,
            norm: w.norm("attn.compressor.norm.weight", HEAD)?,
            query: w.packed(dev, "attn.indexer.wq_b", [32 * INDEX_HEAD, 1280], false)?,
            key: dense("attn.indexer.wk.weight", [INDEX_HEAD, HEAD])?,
            key_norm: w.norm("attn.indexer.k_norm.weight", INDEX_HEAD)?,
            weights: dense("attn.indexer.weights_proj.weight", [32, WIDTH])?,
            keys: try_storage(
                &dev.gpu.raw_device,
                "DeepSeek index keys",
                (tokens / 2).max(1) * INDEX_HEAD * 4,
            )?,
            pending: None,
            trace: Trace::default(),
        })
    }

    pub fn step(
        &mut self,
        dev: &Device,
        cache: &mut shared::Cache,
        rope: &Rotary,
        x: &[f32],
        qr: &[f32],
    ) -> Result<()> {
        let pos = self.trace.indices.len();
        let current = PairInput {
            values: dev.project(&self.values, x)?,
            logits: dev.project(&self.gate, x)?,
        };
        let packed = if let Some(first) = self.pending.take() {
            let id = self.trace.compressed.len();
            let mut latent = norm(&first.pool(current), &self.norm);
            let mut key = norm(&project(dev, &self.key, &latent)?, &self.key_norm);
            rope.rotate::<INDEX_HEAD>(&mut key, pos - 1, false);
            quantize_index(&mut key);
            dev.gpu.queue.write_buffer(
                &self.keys,
                (id * INDEX_HEAD * 4) as u64,
                bytemuck::cast_slice(&key),
            );
            rope.rotate::<HEAD>(&mut latent, pos - 1, false);
            let packed = pack_latent(&mut latent);
            self.trace.compressed.push(latent);
            Some(packed)
        } else {
            self.pending = Some(current);
            None
        };
        let count = self.trace.compressed.len();
        let scores = if count > 0 {
            let mut q = project(dev, &self.query, qr)?;
            rope.rotate::<INDEX_HEAD>(&mut q, pos, false);
            quantize_index(&mut q);
            q.extend(project(dev, &self.weights, x)?.into_iter().map(|v| v / 64.));
            dev.index_scores(&q, &self.keys, count)?
        } else {
            vec![]
        };
        let ids = select(&scores);
        cache.publish(dev, pos, packed.as_ref(), &ids)?;
        self.trace.index_scores.push(scores);
        self.trace.indices.push(ids);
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
        assert!(history.restart(8, 3).is_err());
        history.restart(8, 4)?;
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
        // The third tile raises the peak from 1 to 3. Prior numerator
        // and denominator must be rescaled, counting the sink only once.
        let out = dev.attend(&queries, &kv, WINDOW, Some(history.selection(2 * n - 1)?))?;
        let old = WINDOW as f32 * (-2f32).exp();
        let expected = bf((old + 3. * TOPK as f32) / (old + TOPK as f32 + (-3f32).exp()));
        assert!(out.iter().all(|v| *v == expected));
        Ok(())
    }
}
