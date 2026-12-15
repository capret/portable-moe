//! Only fetch selected experts. A private, bounded pool lets reads progress
//! while the caller submits projections in the model's accumulation order.
use super::{Device, Source, Weights, math};
use crate::deepseek::device::{EXPERT_BYTES, Packed, Part};
use anyhow::{Context, Result, ensure};
use std::{cell::RefCell, fs::File, io::Read, path::Path, sync::mpsc};

// One E8M0 scale per 32 FP4 weights. The three matrices have equal area.
const PART_BYTES: usize = EXPERT_BYTES / 3;

pub(super) struct Readers {
    pool: rayon::ThreadPool,
    buffers: RefCell<[Vec<u8>; 6]>,
    uploads: RefCell<[wgpu::util::StagingBelt; 6]>,
}

enum Pending<'a> {
    Resident(Box<[Part<'static>; 3]>),
    Read(mpsc::Receiver<Result<[Part<'a>; 3]>>),
}

impl Readers {
    pub fn new(dev: &Device) -> Result<Self> {
        let threads = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(6);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("expert-reader-{i}"))
            .build()?;
        Ok(Self {
            pool,
            buffers: RefCell::default(),
            uploads: RefCell::new(std::array::from_fn(|_| {
                wgpu::util::StagingBelt::new(dev.gpu.raw_device.clone(), EXPERT_BYTES as u64)
            })),
        })
    }

    pub fn run(
        &self,
        dev: &Device,
        (root, source): (&Path, &Source),
        w: &Weights<'_>,
        order: [(usize, f32); 6],
        f: &math::Coefficients,
    ) -> Result<Vec<f32>> {
        let mut gpu = dev.experts()?;
        let mut buffers = self.buffers.borrow_mut();
        let mut uploads = self.uploads.borrow_mut();
        let whole = dev.dispatch_pause_ms == 0;
        // This scope executes on the calling thread. All six tasks finish
        // before buffers can be reused, including on read or GPU errors.
        self.pool.in_place_scope(|scope| -> Result<()> {
            let mut pending = Vec::with_capacity(6);
            for (((id, weight), buffer), belt) in order
                .into_iter()
                .zip(buffers.iter_mut())
                .zip(uploads.iter_mut())
            {
                let data = if let Some(hit) = gpu.resident(w.layer, id, weight) {
                    Pending::Resident(Box::new(hit))
                } else {
                    let (send, recv) = mpsc::sync_channel(1);
                    let sliced = source.sliced;
                    scope.spawn(move |_| {
                        // The original shards are already mapped. For a
                        // whole transfer, stage straight from the selected
                        // ranges without an intermediate host copy.
                        let result = if whole && !sliced {
                            Packed::expert(w, Some(id))
                        } else {
                            read_expert(root, sliced, w, id, buffer)
                        }
                        .with_context(|| {
                            format!("reading routed expert {id} in block {}", w.layer)
                        });
                        let _ = send.send(result.map(|parts| {
                            if whole {
                                Part::stage(belt, parts)
                            } else {
                                parts.map(Part::File)
                            }
                        }));
                    });
                    Pending::Read(recv)
                };
                pending.push((id, weight, data));
            }
            for (id, weight, data) in pending {
                let parts = match data {
                    Pending::Read(recv) => recv.recv()??,
                    Pending::Resident(parts) => *parts,
                };
                gpu.routed(id, weight, parts)?;
            }
            Ok(())
        })?;
        if whole {
            for belt in uploads.iter_mut() {
                belt.recall();
            }
        }
        gpu.finish(w, f)
    }
}

fn read_expert<'a>(
    root: &Path,
    sliced: bool,
    w: &Weights<'_>,
    id: usize,
    buf: &'a mut Vec<u8>,
) -> Result<[Packed<'a>; 3]> {
    if sliced {
        let path = root.join(format!("expert-{}-{id}.safetensors", w.layer));
        let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let size = file.metadata()?.len();
        // Bound the header allowance before allocating for any untrusted file.
        ensure!(
            (EXPERT_BYTES as u64..=19 << 20).contains(&size),
            "invalid expert slice size {}",
            path.display()
        );
        buf.resize(size as usize, 0);
        file.read_exact(buf)?;
        return Packed::expert(&Weights::read(buf, true, w.layer)?, Some(id));
    }
    // Original shards contain all experts. Touch just the six selected
    // tensor ranges per expert, keeping their existing scales and packing.
    let [gate, up, down] = Packed::expert(w, Some(id))?;
    buf.resize(EXPERT_BYTES, 0);
    let (a, rest) = buf.split_at_mut(PART_BYTES);
    let (b, c) = rest.split_at_mut(PART_BYTES);
    Ok([gate.stage(a), up.stage(b), down.stage(c)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek::{DEFAULT_DIR, weights};

    #[test]
    #[ignore = "CPU, requires one DeepSeek expert slice"]
    fn shard_and_slice_staging_match() -> Result<()> {
        let root = Path::new(DEFAULT_DIR);
        // Use the original tensor names and bytes in a real slice as a
        // minimal shard. Both paths must produce the same packed matrices.
        let file = weights::open(&root.join("expert-0-104.safetensors"))?;
        let w = Weights::read(&file, false, 0)?;
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let sliced = read_expert(root, true, &w, 104, &mut a)?;
        let mapped = read_expert(root, false, &w, 104, &mut b)?;
        for ((a, b), rows) in sliced.into_iter().zip(mapped).zip([2304, 2304, 5120]) {
            let x = a.chunk(0, rows);
            let y = b.chunk(0, rows);
            assert_eq!(x.key, y.key);
            assert!(x.data == y.data && x.scales == y.scales);
        }
        assert!(read_expert(root, false, &w, 111, &mut b).is_err());
        Ok(())
    }
}
