// A routed expert multiplies E2M1 by activations already rounded to E4M3.
// Both have a common power of two per 32 columns. Accumulate the 32
// products exactly in i32, then align just the 72 or 160 subtotals.
// x contains the original floats, integer units, then one power per tile.
fn expert_tile(row: u32, tile: u32) -> vec2i {
    let count = op.x / 32u;
    if (tile >= count) { return vec2i(0, 0); }
    let index = row * count + tile;
    let base = op.x + 32u * tile;
    var total = 0;
    for (var i = 0u; i < 4u; i++) {
        let packed = weights[index * 4u + i];
        for (var j = 0u; j < 8u; j++) {
            let nibble = packed >> (4u * j);
            // Twice the magnitude for codes 0..7 is 0,1,2,3,4,6,8,12.
            let m = i32((0xc8643210u >> (4u * (nibble & 7u))) & 15u);
            let a = i32(x[base + 8u * i + j]);
            total += a * select(m, -m, (nibble & 8u) != 0u);
        }
    }
    let scale_code = (aux[index / 4u] >> (8u * (index % 4u))) & 255u;
    let power = i32(x[2u * op.x + tile]) + i32(scale_code) - 128;
    // Bias the top bit's exponent so zero can be the reduction identity.
    let top = power + 512 + 31 - i32(countLeadingZeros(u32(abs(total))));
    return vec2i(total, select(0, top, total != 0));
}

fn tile_digits(t: vec2i, peak: u32) -> vec3i {
    let mag = u32(abs(t.x));
    let m = mag << (countLeadingZeros(mag) & 31u);
    let d = aligned(m, peak - u32(t.y));
    return select(d, -d, t.x < 0);
}

@compute @workgroup_size(64)
fn expert_fp4(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let a = expert_tile(group.x, lane);
    let b = expert_tile(group.x, lane + 64u);
    let c = expert_tile(group.x, lane + 128u);
    powers[lane] = u32(max(a.y, max(b.y, c.y)));
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lane < s) { powers[lane] = max(powers[lane], powers[lane + s]); }
        workgroupBarrier();
    }
    let peak = powers[0];
    digits[lane] = tile_digits(a, peak) + tile_digits(b, peak) + tile_digits(c, peak);
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lane < s) { digits[lane] += digits[lane + s]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let v = bf(fixed_float(digits[0], i32(peak) - 512 - 47));
        let row = op.y + group.x;
        if (op.w == 2u) {
            out[row] = v;
        } else {
            // Preserve router order and leave final rounding to the shared expert.
            out[row] += v;
        }
    }
}
