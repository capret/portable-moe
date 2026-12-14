//! Dense K-quant projections are converted one matrix at a time to the
//! engine's Q8_0 stripes. Routed experts retain the original K-quant bytes.
use super::{Q2K, Q4K, Q6K, Q8};
use anyhow::{Result, bail, ensure};
use half::f16;
use rayon::prelude::*;
use std::borrow::Cow;

pub(crate) const Q2: usize = 84;
pub(crate) const Q3: usize = 110;
pub(crate) const Q4: usize = 144;
pub(crate) const Q5: usize = 176;
pub(crate) const Q6: usize = 210;

#[inline]
pub(crate) fn factors<const BLOCK: usize>(block: &[u8]) -> (f32, f32) {
    let p = if BLOCK == Q2 { 80 } else { 0 };
    let get = |i| f16::from_le_bytes([block[i], block[i + 1]]).to_f32();
    (get(p), get(p + 2))
}

/// Scale and minimum codes. Q2_K uses one byte per group of 16, Q4_K
/// packs eight pairs of six-bit codes into 12 bytes.
#[inline]
pub(crate) fn scales<const BLOCK: usize>(block: &[u8], group: usize) -> (f32, f32) {
    let (s, m) = if BLOCK == Q2 {
        (block[group] & 15, block[group] >> 4)
    } else if group < 4 {
        (block[4 + group] & 63, block[8 + group] & 63)
    } else {
        let low = block[8 + group];
        (
            (low & 15) | ((block[group] >> 6) << 4),
            (low >> 4) | ((block[group + 4] >> 6) << 4),
        )
    };
    (s as f32, m as f32)
}

#[inline]
fn half(bytes: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([bytes[i], bytes[i + 1]]).to_f32()
}

#[inline]
pub(crate) fn decode<const BLOCK: usize>(block: &[u8], i: usize) -> f32 {
    if BLOCK == Q6 {
        let stripe = i / 128;
        let lo = block[stripe * 64 + i % 64] >> (4 * (i / 64 % 2)) & 15;
        let hi = block[128 + stripe * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3;
        let scale = block[192 + i / 16] as i8;
        return half(block, 208) * scale as f32 * ((lo | hi << 4) as f32 - 32.);
    }
    if BLOCK == Q3 {
        let g = i / 16;
        let lo = block[96 + g % 8] >> (4 * (g / 8)) & 15;
        let hi = block[104 + g % 4] >> (2 * (g / 4)) & 3;
        let scale = (lo | hi << 4) as f32 - 32.;
        let code = block[32 + i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3;
        let negative = block[i % 32] & (1 << (i / 32)) == 0;
        return half(block, 108) * scale * (code as f32 - if negative { 4. } else { 0. });
    }
    let (d, min) = factors::<BLOCK>(block);
    let (group, code) = if BLOCK == Q2 {
        (
            i / 16,
            block[16 + i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3,
        )
    } else {
        (i / 32, {
            let start = if BLOCK == Q5 { 48 } else { 16 };
            let lo = block[start + i / 64 * 32 + i % 32] >> (4 * (i / 32 % 2)) & 15;
            if BLOCK == Q5 {
                lo | ((block[16 + i % 32] >> (i / 32) & 1) << 4)
            } else {
                lo
            }
        })
    };
    let (s, m) = scales::<BLOCK>(block, group);
    code as f32 * (s * d) - m * min
}

fn convert<const BLOCK: usize>(src: &[u8]) -> Result<Vec<u8>> {
    ensure!(src.len().is_multiple_of(BLOCK), "incomplete K block");
    let mut dst = vec![0; src.len() / BLOCK * 272];
    let pack = |(b, out): (&[u8], &mut [u8])| {
        for (j, chunk) in out.chunks_exact_mut(34).enumerate() {
            let values: [f32; 32] = std::array::from_fn(|i| decode::<BLOCK>(b, 32 * j + i));
            let peak = values.iter().fold(0f32, |p, x| p.max(x.abs()));
            let scale = peak / 127.;
            let inv = if peak > 0. { scale.recip() } else { 0. };
            chunk[..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
            for (byte, v) in chunk[2..].iter_mut().zip(values) {
                *byte = (v * inv).round() as i8 as u8;
            }
        }
    };
    if src.len() <= BLOCK * 8 {
        src.chunks_exact(BLOCK)
            .zip(dst.chunks_exact_mut(272))
            .for_each(pack);
    } else {
        src.par_chunks_exact(BLOCK)
            .zip(dst.par_chunks_exact_mut(272))
            .with_min_len(256)
            .for_each(pack);
    }
    Ok(dst)
}

pub(super) fn to_q8(kind: u32, src: &[u8]) -> Result<Cow<'_, [u8]>> {
    Ok(match kind {
        Q8 => Cow::Borrowed(src),
        Q2K => Cow::Owned(convert::<Q2>(src)?),
        Q4K => Cow::Owned(convert::<Q4>(src)?),
        Q6K => Cow::Owned(convert::<Q6>(src)?),
        _ => bail!("unsupported dense GGUF type {kind}"),
    })
}

#[test]
fn q3_signed_groups_and_q6_quarters() {
    let mut a = [0u8; Q3];
    a[108..].copy_from_slice(&f16::ONE.to_le_bytes());
    a[96] = 0x21;
    a[104] = 0b10_00_10_10;
    a[32] = 0b10_01_00_11;
    a[0] = 1;
    assert_eq!(decode::<Q3>(&a, 0), 3.);
    assert_eq!(decode::<Q3>(&a, 128), -4. * (-30.));
    let mut b = [0u8; Q6];
    b[208..].copy_from_slice(&f16::ONE.to_le_bytes());
    b[192..208].fill(255);
    b[0] = 0x12;
    b[128] = 0b00_11_10_01;
    assert_eq!(decode::<Q6>(&b, 0), 14.);
    assert_eq!(decode::<Q6>(&b, 64), -17.);
    assert_eq!(decode::<Q6>(&b, 128), 32.);
    assert_eq!(convert::<Q6>(&b).unwrap().len(), 272);
    assert!(matches!(to_q8(Q8, &[0; 34]).unwrap(), Cow::Borrowed(_)));
}
