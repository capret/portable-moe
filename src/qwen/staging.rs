//! Exact GGUF transfers into the expert pool. A routing wave only contains
//! disjoint destinations, so copying can be reordered after slot selection.
use super::{cache::EXPERT_BYTES, gguf::Experts};
use rayon::prelude::*;
use wgpu::{Buffer, BufferSize, CommandEncoder, WriteOnly, util::StagingBelt};

pub(super) const CHUNK: usize = 8;
type Parts<'a> = [&'a [u8]; 3];

pub(super) fn down_tag(down: &[u8]) -> [u8; 4] {
    ((down.len() / 4096) as u32).to_le_bytes()
}

pub(super) fn pack(mut dst: WriteOnly<'_, [u8]>, parts: Parts<'_>) {
    for src in parts {
        let (mut head, rest) = dst.split_at(src.len());
        head.copy_from_slice(src);
        dst = rest;
    }
    // Qwen3.5/3.6 alternate Q2_K and Q3_K down projections. The slot
    // stride stays fixed for all transfer kernels. Store the block byte
    // count in the last unused word, leaving the packed weights untouched.
    if !dst.is_empty() {
        let tail_at = dst.len() - 4;
        let (_, mut tail) = dst.split_at(tail_at);
        tail.copy_from_slice(&down_tag(parts[2]));
    }
}

// Limit the fan-out even when the machine has many CPU cores. The mapped
// bytes are write-only, so the worker never has to read device memory.
pub(super) fn fill_bank(
    dst: wgpu::BufferSlice<'_>,
    experts: &Experts<'_>,
    first: usize,
    count: usize,
) {
    debug_assert_eq!(dst.size().get(), (count * EXPERT_BYTES) as u64);
    let group = count.div_ceil(8).max(2);
    (0..count).into_par_iter().step_by(group).for_each(|start| {
        let end = (start + group).min(count);
        let mut view = dst
            .slice((start * EXPERT_BYTES) as u64..(end * EXPERT_BYTES) as u64)
            .get_mapped_range_mut();
        for i in start..end {
            let offset = (i - start) * EXPERT_BYTES;
            pack(
                view.slice(offset..offset + EXPERT_BYTES),
                experts.parts(first + i),
            );
        }
    });
}

// Group consecutive destination slots up to the existing belt chunk size.
// Runs never cross a wave boundary, where the same slot can be overwritten.
fn runs(misses: &[(usize, usize)]) -> impl Iterator<Item = &[(usize, usize)]> {
    let mut remaining = misses;
    std::iter::from_fn(move || {
        let &(_, first) = remaining.first()?;
        let n = remaining
            .iter()
            .take(CHUNK)
            .enumerate()
            .take_while(|(i, (_, slot))| *slot == first + i)
            .count();
        let (run, tail) = remaining.split_at(n);
        remaining = tail;
        Some(run)
    })
}

pub(super) fn stage_wave(
    belt: &mut StagingBelt,
    encoder: &mut CommandEncoder,
    pool: &Buffer,
    misses: &mut [(usize, usize)],
    experts: &Experts<'_>,
) -> u64 {
    misses.sort_unstable_by_key(|&(_, slot)| slot);
    let mut jobs = Vec::with_capacity(misses.len());
    let mut calls = 0;
    for run in runs(misses) {
        let start = (run[0].1 * EXPERT_BYTES) as u64;
        let len = BufferSize::new((run.len() * EXPERT_BYTES) as u64).unwrap();
        let slice = belt.allocate(len, BufferSize::new(wgpu::MAP_ALIGNMENT).unwrap());
        encoder.copy_buffer_to_buffer(slice.buffer(), slice.offset(), pool, start, len.get());
        calls += 1;
        for (i, &(id, _)) in run.iter().enumerate() {
            let offset = slice.offset() + (i * EXPERT_BYTES) as u64;
            jobs.push((slice.buffer().clone(), offset, experts.parts(id)));
        }
    }
    let grain = jobs.len().div_ceil(8).max(2);
    jobs.into_par_iter()
        .with_min_len(grain)
        .for_each(|(buf, offset, parts)| {
            let mut view = buf
                .slice(offset..offset + EXPERT_BYTES as u64)
                .get_mapped_range_mut();
            pack(view.slice(..), parts);
        });
    calls
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_runs_stop_at_gaps_and_chunk_capacity() {
        let mut misses: Vec<_> = (1..=CHUNK + 2)
            .chain([17, 19, 20, 21])
            .rev()
            .enumerate()
            .collect();
        misses.sort_unstable_by_key(|&(_, slot)| slot);
        let segments: Vec<_> = runs(&misses).collect();
        assert_eq!(
            segments.iter().map(|r| r.len()).collect::<Vec<_>>(),
            [CHUNK, 2, 1, 3]
        );
        assert_eq!(segments.concat(), misses);
        assert_eq!(runs(&[]).count(), 0);
        assert_eq!(runs(&[(2, 3)]).count(), 1);
    }

    #[test]
    #[ignore = "requires a Vulkan GPU and the Qwen4 checkpoint"]
    fn staged_wave_matches_gguf() -> anyhow::Result<()> {
        use crate::qwen::{
            DEFAULT_DIR,
            device::{DeviceGraph, storage},
            gguf::Checkpoint,
            profile::Profiler,
        };
        let graph = DeviceGraph::new(crate::gpu::Gpu::open());
        let checkpoint = Checkpoint::open(std::path::Path::new(DEFAULT_DIR))?;
        let experts = Experts::load(&checkpoint, 19)?;
        let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
        let mut belt = DeviceGraph::new_belt(&graph.device);
        let pool = storage(&graph.device, "test wave", 12 * EXPERT_BYTES);
        let mut expected = [None; 12];
        for (mut misses, calls) in [
            (
                vec![
                    (39, 11),
                    (11, 8),
                    (77, 2),
                    (9, 3),
                    (31, 1),
                    (15, 0),
                    (44, 6),
                    (90, 4),
                    (78, 7),
                    (22, 5),
                ],
                3,
            ),
            (vec![(51, 8), (99, 4), (11, 3), (45, 5)], 2),
        ] {
            let mut encoder = graph.encoder();
            for &(id, slot) in &misses {
                expected[slot] = Some(id);
            }
            assert_eq!(
                stage_wave(&mut belt, &mut encoder, &pool, &mut misses, &experts),
                calls
            );
            belt.finish();
            graph.queue.submit([encoder.finish()]);
            belt.recall();
            for (slot, id) in expected.iter().enumerate() {
                let mut encoder = graph.encoder();
                encoder.copy_buffer_to_buffer(
                    &pool,
                    (slot * EXPERT_BYTES) as u64,
                    &graph.scratch,
                    0,
                    EXPERT_BYTES as u64,
                );
                let data = graph.read(encoder, 0, 1, EXPERT_BYTES / 4, 1, &mut profiler)?;
                let bytes = bytemuck::cast_slice::<f32, u8>(&data);
                if let Some(id) = id {
                    assert!(
                        bytes == experts.parts(*id).concat(),
                        "mismatch for slot {slot}, expert {id}"
                    );
                } else {
                    assert!(bytes.iter().all(|b| *b == 0), "touched gap at slot {slot}");
                }
            }
        }
        Ok(())
    }
}
