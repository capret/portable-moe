use cubecl::prelude::*;

use crate::quant::{PER_WORD, WORDS_PER_BLOCK};

// A workgroup owns one output channel and up to four token rows. The x lanes
// divide the dot product. The y lanes consume the same packed weight words.
pub(super) const LANES: usize = 32;
const REDUCTION_STEPS: usize = LANES.ilog2() as usize;

#[cube(launch)]
pub(super) fn project_q4(
    words: &Array<u32>,
    scales: &Array<f32>,
    input: &Array<f32>,
    output: &mut Array<f32>,
    #[comptime] columns: usize,
    #[comptime] rows: usize,
    #[comptime] tile: usize,
) {
    let lane = UNIT_POS_X as usize;
    let local_token = UNIT_POS_Y as usize;
    let token = CUBE_POS_Y as usize * tile + local_token;
    let row = CUBE_POS_X as usize;
    let blocks = comptime![columns.div_ceil(crate::quant::BLOCK)];
    let word_count = comptime![columns.div_ceil(PER_WORD)];
    let mut sum = 0.0f32;
    if token < input.len() / columns {
        let mut index = lane;
        while index < word_count {
            let word = words[row * blocks * WORDS_PER_BLOCK + index];
            let scale = scales[row * blocks + index / WORDS_PER_BLOCK];
            let mut partial = 0.0f32;
            #[unroll]
            for nibble in 0..PER_WORD {
                let col = index * PER_WORD + nibble;
                if comptime![columns.is_multiple_of(PER_WORD)] || col < columns {
                    let code = (word >> ((nibble * 4) as u32)) & 15;
                    partial += (f32::cast_from(code) - 8.0) * input[token * columns + col];
                }
            }
            sum += scale * partial;
            index += LANES;
        }
    }

    // Shared memory works at either wave width. Every lane, including a
    // padded token in the last tile, participates in every barrier.
    let pos = local_token * LANES + lane;
    let mut shared = SharedMemory::<f32>::new(comptime![LANES * tile]);
    shared[pos] = sum;
    sync_cube();
    #[unroll]
    for step in 0..REDUCTION_STEPS {
        let stride = LANES >> (step + 1);
        if lane < stride {
            shared[pos] += shared[pos + stride];
        }
        sync_cube();
    }
    if lane == 0 && token < input.len() / columns {
        output[token * rows + row] = shared[pos];
    }
}
