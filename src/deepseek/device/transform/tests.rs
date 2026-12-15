//! Host checks for the normalization shader. Run without an adapter.
use crate::deepseek::{
    WIDTH,
    math::{self, Rotary, bf},
};

fn exponent(value: f32) -> u32 {
    ((value.to_bits() >> 23) & 255).max(1)
}

// Model the shader's base-32768 multiply and independently check it with u128.
fn above(sum: u128, peak: u32, r: u32, width: usize) -> bool {
    let mut digits: [u32; 9] = std::array::from_fn(|i| ((sum >> (15 * i)) & 32767) as u32);
    let m = 2 * ((r & 0x7fffff) | 0x800000) + 1;
    for _ in 0..2 {
        let mut carry = 0;
        for d in &mut digits {
            let p = *d * (m & 32767) + carry;
            carry = (p >> 15) + *d * (m >> 15);
            *d = p & 32767;
        }
        assert_eq!(carry, 0);
    }
    let product = digits
        .into_iter()
        .rev()
        .fold(0u128, |n, d| (n << 15) + u128::from(d));
    assert_eq!(product, sum * u128::from(m).pow(2));
    let shift = 476 - peak - 2 * exponent(f32::from_bits(r));
    let target = (width as u128) << shift;
    product < target || (product == target && r & 1 != 0)
}

fn inverse(x: &[f32]) -> f32 {
    const EPS: f32 = 1e-20;
    let peak = x.iter().fold(exponent(EPS), |p, &v| p.max(exponent(v * v)));
    let aligned = |v: f32| {
        if v == 0. {
            return 0;
        }
        let mantissa = u128::from((v.to_bits() & 0x7fffff) | 0x800000);
        (mantissa << 24)
            .checked_shr(peak - exponent(v))
            .unwrap_or_default()
    };
    let epsilon = (3_169_126_500u128 << 16) + 37_393;
    assert_eq!(epsilon, (1e-20f64 * 2f64.powi(114)) as u128);
    let correction = epsilon.checked_shr(peak - 60).unwrap_or_default();
    let sum = x.iter().map(|&v| aligned(v * v)).sum::<u128>() + correction * x.len() as u128;
    let mean = (sum as f32) * 2f32.powi(peak as i32 - 174) / x.len() as f32;
    let mut r = mean.sqrt().recip().to_bits();
    for _ in 0..8 {
        if above(sum, peak, r, x.len()) {
            r += 1;
        } else if !above(sum, peak, r - 1, x.len()) {
            r -= 1;
        } else {
            return f32::from_bits(r);
        }
    }
    panic!("midpoint refinement did not converge")
}

#[test]
fn rms_matches_cpu_for_all_projection_widths() {
    for width in [128, 512, 1280, WIDTH] {
        assert_eq!(inverse(&vec![0.; width]), math::inv_rms(&vec![0.; width]));
        for power in [-36, -32, -14, -3, 0, 7, 16] {
            for seed in 1..=12 {
                let v: Vec<_> = (0..width)
                    .map(|i| {
                        let x = ((i * seed * 173 + 29) % 8191) as f32 - 4096.;
                        bf(x * 2f32.powi(power - 12))
                    })
                    .collect();
                assert_eq!(inverse(&v), math::inv_rms(&v));
            }
        }
    }
}

#[test]
fn rotary_pairs_leave_head_prefix_intact() {
    for dim in [128, 512] {
        for compressed in [false, true] {
            let rope = Rotary::new(compressed);
            for pos in [0, 4, 127, 512, 1025] {
                for inverse in [false, true] {
                    let factors = rope.factors(pos, inverse);
                    let x: Vec<_> = (0..dim * 2).map(|i| bf(i as f32 / 17.)).collect();
                    let mut expected = x.clone();
                    if dim == 128 {
                        rope.rotate::<128>(&mut expected, pos, inverse);
                    } else {
                        rope.rotate::<512>(&mut expected, pos, inverse);
                    }
                    for (i, &v) in x.iter().enumerate() {
                        let j = i % dim;
                        let y = if j < dim - 64 {
                            v
                        } else {
                            let [s, c] = factors[(j + 64 - dim) / 2];
                            let b = x[i ^ 1] * s;
                            bf(if i % 2 == 0 { v * c - b } else { b + v * c })
                        };
                        assert_eq!(y, expected[i]);
                    }
                }
            }
        }
    }
}

#[test]
fn packed_streams_preserve_bf16_bits_and_check_both_halves() {
    let mut pairs = vec![0.; 2 * WIDTH];
    pairs[0] = f32::from_bits(0x0000_bf80);
    pairs[WIDTH + 1] = f32::from_bits(0x4000_8000);
    let s = super::unpack_streams(&pairs).unwrap();
    assert_eq!(s[0], -1.);
    assert_eq!(s[WIDTH].to_bits(), 0);
    assert_eq!(s[2 * WIDTH + 1].to_bits(), (-0f32).to_bits());
    assert_eq!(s[3 * WIDTH + 1], 2.);
    for invalid in [0x0000_7f80, 0xff80_0000, 0x7fc0_0000, 0x0000_ffc0] {
        pairs[1] = f32::from_bits(invalid);
        assert!(super::unpack_streams(&pairs).is_err());
    }
    assert!(super::unpack_streams(&pairs[..WIDTH]).is_err());
}

#[test]
fn packed_stream_coefficients_follow_cpu_update_order() {
    let streams: Vec<_> = (0..4 * WIDTH)
        .map(|i| bf((i % 1777) as f32 / 731. - 1.))
        .collect();
    let update = &streams[..WIDTH];
    let logits: Vec<_> = (0..24).map(|i| (i as f64 - 10.) * 0.23).collect();
    let a = math::coefficients(&streams, &logits, &[1.; 3], &[0.; 24]);
    let params = a.packed();
    let expected = a.expand(&streams, update);
    let input = math::collapse(&expected, a.pre);
    for i in 0..WIDTH {
        let mut collapsed = 0.;
        for j in 0..4 {
            let mut mixed = 0.;
            for k in 0..4 {
                mixed += params[8 + 4 * k + j] * streams[k * WIDTH + i];
            }
            let v = bf(mixed + params[4 + j] * update[i]);
            assert_eq!(v, expected[j * WIDTH + i]);
            collapsed += params[j] * v;
        }
        assert_eq!(bf(collapsed), input[i]);
    }
}
