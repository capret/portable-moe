//! Independent row chunks with a common activation can share an upload,
//! command submission, and mapped readback without changing the dot products.
use super::{CHUNK, Device, Dispatch, Key, MAX_VALUES};
use anyhow::{Result, ensure};

pub struct Chunk<'a> {
    pub key: Key,
    pub data: &'a [u8],
    pub scales: Option<&'a [u8]>,
}

// One checked weight view for a complete matrix. Grouped projections
// and device-resident experts use the same global row and scale offsets.
pub struct Packed<'a> {
    layer: usize,
    name: String,
    cols: usize,
    routed: bool,
    data: &'a [u8],
    scales: &'a [u8],
}

impl<'a> Packed<'a> {
    pub fn load(
        w: &crate::deepseek::weights::Weights<'a>,
        name: &str,
        shape: [usize; 2],
        routed: bool,
    ) -> Result<Self> {
        let (data, scales) = w.packed_bytes(name, shape, routed)?;
        Ok(Self {
            layer: w.layer,
            name: name.into(),
            cols: shape[1],
            routed,
            data,
            scales,
        })
    }

    // Copy the original packed bytes from a mapped shard on a reader
    // thread. The caller owns the buffer through the last queue upload.
    pub fn stage(self, dst: &mut [u8]) -> Packed<'_> {
        let (data, scales) = dst.split_at_mut(self.data.len());
        data.copy_from_slice(self.data);
        scales.copy_from_slice(self.scales);
        Packed {
            layer: self.layer,
            name: self.name,
            cols: self.cols,
            routed: self.routed,
            data,
            scales,
        }
    }

    pub fn chunk(&self, first: usize, count: usize) -> Chunk<'_> {
        let cols = self.cols;
        let (stride, tile, bits) = if self.routed {
            (cols / 2, 1, 4)
        } else {
            (cols, 32, 8)
        };
        debug_assert!(first.is_multiple_of(tile) && count.is_multiple_of(tile));
        Chunk {
            key: Key {
                layer: Some(self.layer),
                name: self.name.clone(),
                first,
                shape: [count, cols],
                bits,
            },
            data: &self.data[first * stride..][..count * stride],
            scales: Some(&self.scales[first / tile * (cols / 32)..][..count / tile * (cols / 32)]),
        }
    }
}

#[derive(Default)]
pub(super) struct Batch {
    chunks: usize,
    rows: usize,
    bytes: usize,
    terms: usize,
}

pub(super) fn batch_limits(paced: bool) -> (usize, usize, usize) {
    if paced {
        (4, 10 << 20, 8192 * CHUNK)
    } else {
        (8, 32 << 20, 32 * 1024 * CHUNK)
    }
}

impl Batch {
    pub(super) fn record(&mut self, rows: usize, cols: usize, bytes: usize) {
        self.chunks += 1;
        self.rows += rows;
        self.bytes += bytes;
        self.terms += rows * cols;
    }

    pub(super) fn fits(&self, rows: usize, cols: usize, bytes: usize, paced: bool) -> bool {
        // The original largest chunk has 8,192 columns (attn.wo_b).
        // Keep even a multi-dispatch paced batch within that work limit
        // and the existing 10 MiB vocabulary upload bound, cache hits included.
        let (count, byte_limit, terms) = batch_limits(paced);
        self.chunks < count
            && self.rows + rows <= MAX_VALUES
            && self.bytes + bytes <= byte_limit
            && self.terms + rows * cols <= terms
    }
}

impl Device {
    pub fn project_bf16(
        &self,
        layer: Option<usize>,
        name: &str,
        raw: &[u8],
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let stride = 2 * x.len();
        ensure!(
            stride != 0 && !raw.is_empty() && raw.len().is_multiple_of(stride),
            "invalid BF16 rows in {name}"
        );
        let chunks = raw
            .chunks(CHUNK * stride)
            .enumerate()
            .map(|(index, data)| Chunk {
                key: Key {
                    layer,
                    name: name.into(),
                    first: index * CHUNK,
                    shape: [data.len() / stride, x.len()],
                    bits: 16,
                },
                data,
                scales: None,
            });
        self.project_chunks(x, chunks)
    }

    pub fn project_chunks<'a>(
        &self,
        x: &[f32],
        chunks: impl Iterator<Item = Chunk<'a>>,
    ) -> Result<Vec<f32>> {
        ensure!(
            !x.is_empty()
                && x.len().is_multiple_of(4)
                && x.len() <= 4 * crate::deepseek::WIDTH
                && x.iter().all(|v| v.is_finite() && v.to_bits() & 65535 == 0),
            "expected BF16-exact input for a projection batch"
        );
        let mut chunks = chunks.peekable();
        let mut output = Vec::new();
        while let Some(first) = chunks.peek() {
            let bits = first.key.bits;
            let mut batch = Batch::default();
            let mut matrices = Vec::new();
            while let Some(chunk) = chunks.peek() {
                let [rows, cols] = chunk.key.shape;
                let bytes = chunk.data.len() + chunk.scales.map_or(0, <[u8]>::len);
                ensure!(
                    cols == x.len() && (1..=CHUNK).contains(&rows),
                    "invalid projection chunk"
                );
                if bits != chunk.key.bits
                    || !batch.fits(rows, cols, bytes, self.dispatch_pause_ms != 0)
                {
                    break;
                }
                let chunk = chunks.next().unwrap();
                matrices.push(self.projection_weight(chunk, batch.chunks)?);
                batch.record(rows, cols, bytes);
            }
            ensure!(batch.chunks > 0, "projection chunk exceeds batch limit");
            let jobs: Vec<_> = matrices
                .iter()
                .map(|m| Dispatch {
                    buffers: [&m.data, &m.scales],
                    groups: m.rows,
                    count: m.rows,
                })
                .collect();
            // op.y is the input group stride. Even a short final dispatch
            // uses input group zero. These outputs need FP32, so use WGSL's
            // existing ties-to-even conversion instead of copying five digits.
            let values = self.run_batch(
                &self.fixed,
                x,
                [x.len() as u32, CHUNK as u32, bits, 0],
                &jobs,
            )?;
            let mut work = self.work.get();
            work.peak_projection_terms = work.peak_projection_terms.max(batch.terms);
            self.work.set(work);
            output.extend(values);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pacing_limits_work_even_for_cached_chunks() {
        let empty = Batch::default();
        for cols in [1280, 2304, 4096, 5120, 6144, 8192] {
            assert!(empty.fits(CHUNK, cols, cols * CHUNK + cols, true));
        }
        assert!(!empty.fits(CHUNK, 8192 + 32, 9 << 20, true));
        assert!(empty.fits(CHUNK, 5120, 10 << 20, true));
        let prior = Batch {
            chunks: 1,
            rows: CHUNK,
            bytes: 10 << 20,
            terms: 5120 * CHUNK,
        };
        assert!(!prior.fits(1, 5120, 10240, true));
        assert!(prior.fits(CHUNK, 5120, 10 << 20, false));
        let packed = Batch {
            chunks: 3,
            rows: 3072,
            bytes: 2304 * 1536,
            terms: 2304 * 3072,
        };
        assert!(!packed.fits(CHUNK, 2304, 2304 * 512, true));
        assert!(packed.fits(512, 2304, 2304 * 256, true));
        // 2,304-row gate and up projections end with a 256-row tail.
        let gate = Batch {
            chunks: 1,
            rows: CHUNK,
            bytes: 5120 * CHUNK,
            terms: 5120 * CHUNK,
        };
        assert!(gate.fits(256, 5120, 5120 * 256 + 1280, true));
        assert!(!gate.fits(CHUNK, 5120, 5120 * CHUNK, true));
        let full = Batch {
            chunks: 4,
            ..Default::default()
        };
        assert!(!full.fits(1, 32, 32, true));
        assert!(full.fits(1, 32, 32, false));
    }
}
