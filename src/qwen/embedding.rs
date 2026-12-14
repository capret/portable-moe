//! The host resolves the hashed PLE rows and uploads one packed batch.
//! Reuse the empty output workspace before any target layer runs.
use super::{
    MAX_PREFILL,
    device::{Builder, DeviceGraph, Dispatch, VOCAB},
    gguf::Checkpoint,
};
use anyhow::Result;
use rayon::prelude::*;

// Position, slot, reserved, sample phase, 64 Q8_0 blocks, 64 IQ4_NL blocks.
const ROW_BYTES: usize = 16 + 64 * (34 + 18);
// The host can queue route maps before expansion. Borrow the rank
// workspace only after those maps, before the first expert dispatch.
const START: usize = VOCAB + super::prompt::RANKS;
const _: () = assert!(START + MAX_PREFILL * ROW_BYTES / 4 <= super::BATCH * VOCAB);

pub(super) fn build(graph: &DeviceGraph, weights: &Checkpoint, state: &wgpu::Buffer) -> Dispatch {
    let mut b = Builder {
        graph,
        checkpoint: weights,
        state,
        prefix: String::new(),
        ops: vec![],
    };
    let row_bytes = row_bytes(weights);
    b.dispatch(
        "expand_prompt",
        8,
        None,
        [
            (graph.logits + START) as u32,
            (row_bytes / 4) as u32,
            u32::from(weights.model.profile().per_layer_embeddings),
            0,
        ],
    );
    b.ops.pop().unwrap()
}

fn row_bytes(weights: &Checkpoint) -> usize {
    if weights.model.profile().per_layer_embeddings {
        ROW_BYTES
    } else {
        16 + 64 * 34
    }
}

pub(super) fn upload(
    graph: &DeviceGraph,
    weights: &Checkpoint,
    offset: usize,
    tokens: &[u32],
    positions: std::ops::Range<usize>,
    slot: usize,
    phase: usize,
) -> Result<()> {
    let n = positions.len();
    debug_assert!(offset + n <= graph.prefill_limit);
    let stride = row_bytes(weights);
    let mut packed = vec![0u8; n * stride];
    let fill = |(i, dst): (usize, &mut [u8])| -> Result<()> {
        let pos = positions.start + i;
        let sample = if i == 0 { phase } else { 0 };
        let header = [pos as f32, slot as f32, 0., sample as f32];
        dst[..16].copy_from_slice(bytemuck::bytes_of(&header));
        let (input, ple) = dst[16..].split_at_mut(64 * 34);
        weights.write_token(tokens[pos] as usize, input)?;
        if ple.is_empty() {
            return Ok(());
        }
        for (out, row) in ple
            .chunks_exact_mut(72)
            .zip(weights.ple_blocks(tokens, pos)?)
        {
            out.copy_from_slice(row);
        }
        Ok(())
    };
    // Hashed rows can touch many distant file pages. Gather bounded chunks
    // concurrently for a prompt. Keep the short decode path synchronous.
    if n >= 64 {
        packed
            .par_chunks_exact_mut(stride)
            .enumerate()
            .with_min_len(n.div_ceil(8))
            .try_for_each(fill)?;
    } else {
        packed
            .chunks_exact_mut(stride)
            .enumerate()
            .try_for_each(fill)?;
    }
    graph.queue.write_buffer(
        &graph.scratch,
        ((graph.logits + START) * 4 + offset * stride) as u64,
        &packed,
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan and the Qwen4 Q2_K checkpoint"]
fn packed_prompt_matches_cpu() -> Result<()> {
    use super::{DEFAULT_DIR, device::*, profile::Profiler};
    let graph = DeviceGraph::new(crate::gpu::Gpu::open());
    let checkpoint = Checkpoint::open(std::path::Path::new(DEFAULT_DIR))?;
    let state = storage(&graph.device, "unused state", 16);
    let op = build(&graph, &checkpoint, &state);
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let ids = [314, 65536, 0, 17, 248044, 248319, 81, 3, 42, 248044, 7, 37].repeat(6);
    for start in [0, 2] {
        let n = ids.len() - start;
        // Upload independent segments including a singleton, then expand
        // them in one pass as for a continuous batch.
        upload(&graph, &checkpoint, 0, &ids, start..start + 1, 2, 11)?;
        upload(&graph, &checkpoint, 1, &ids, start + 1..ids.len(), 3, 5)?;
        let mut encoder = graph.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            op.run(&mut pass, n, false);
        }
        graph.queue.submit([encoder.finish()]);
        for (offset, width) in [(POSITION, 4), (STREAM, 8192), (PLE, 2048)] {
            let actual = graph.read(graph.encoder(), offset, STRIDE, width, n, &mut profiler)?;
            for (i, data) in actual.chunks_exact(width).enumerate() {
                let pos = i + start;
                let (token, extra) = checkpoint.embeddings(&ids, pos)?;
                let expected = match offset {
                    STREAM => token.repeat(4),
                    PLE => extra,
                    _ => vec![
                        pos as f32,
                        if i == 0 { 2. } else { 3. },
                        0.,
                        match i {
                            0 => 11.,
                            1 => 5.,
                            _ => 0.,
                        },
                    ],
                };
                for (k, (&a, &b)) in data.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "row {i}, offset {offset}, index {k}"
                    );
                }
            }
        }
    }
    Ok(())
}
