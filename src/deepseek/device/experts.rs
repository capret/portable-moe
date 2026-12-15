//! Incremental MoE. Keep the activation, gate/up projections and ordered
//! expert sum on the device. The shared expert passes the sum directly to stream expansion.
use super::{CHUNK, Device, Key, Matrix, Packed, try_storage};
use crate::deepseek::{WIDTH, math, weights::Weights};
use anyhow::{Result, ensure};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoder};

pub const HIDDEN: usize = 2304;
pub const EXPERT_BYTES: usize = WIDTH * HIDDEN / 32 * 17 * 3;
const PAIR_ROWS: usize = 768;
const PROJECT: u32 = 2;
const ADD: u32 = 3;
const FINISH: u32 = 4;

pub(super) struct Scratch {
    gate: Buffer,
    up: Buffer,
    hidden: Buffer,
    silu: Buffer,
    // Each dispatch within a single submission needs distinct constants.
    params: [Buffer; 8],
}

fn silu_table() -> Vec<f32> {
    (0..=u16::MAX)
        .map(|code| {
            let v = f32::from_bits(u32::from(code) << 16);
            if !v.is_finite() {
                return 0.;
            }
            let a = v.min(10.);
            a / (1. + math::exp32(-a))
        })
        .collect()
}

impl Scratch {
    fn new(dev: &Device) -> Result<Self> {
        let gpu = &dev.gpu.raw_device;
        Ok(Self {
            gate: try_storage(gpu, "expert gate", HIDDEN * 4)?,
            up: try_storage(gpu, "expert up", HIDDEN * 4)?,
            hidden: try_storage(gpu, "expert FP8 activation", (2 * HIDDEN + HIDDEN / 32) * 4)?,
            silu: dev.upload(
                "BF16 gate to FP32 SiLU",
                bytemuck::cast_slice(&silu_table()),
            )?,
            params: std::array::from_fn(|_| {
                gpu.create_buffer(&BufferDescriptor {
                    label: Some("expert constants"),
                    size: 16,
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            }),
        })
    }
}

pub struct Experts<'a> {
    dev: &'a Device,
    scratch: &'a Scratch,
    count: usize,
    previous: Option<usize>,
}

// Quantization has already rounded each group to a power-of-two grid.
// Even at the top of the E4M3 range, a group spans at most 17 binary
// places below its largest exponent. Append the exact integer coordinates
// used by routed experts. The shared FP8 expert reads the original floats.
#[cfg(test)]
fn expert_input(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    let mut values = vec![0.; 2 * n + n / 32];
    values[..n].copy_from_slice(input);
    for (i, tile) in input.chunks_exact(32).enumerate() {
        let peak = tile.iter().fold(1e-4f32, |v, t| v.max(t.abs()));
        let e = (peak.to_bits() >> 23) - 17;
        let unit = f32::from_bits(e << 23);
        for (j, &v) in tile.iter().enumerate() {
            values[n + i * 32 + j] = v / unit;
        }
        values[2 * n + i] = e as f32 - 127.;
    }
    values
}

impl Device {
    // finish_attention has already prepared the input on this queue.
    pub fn experts(&self) -> Result<Experts<'_>> {
        if self.experts.get().is_none() {
            let _ = self.experts.set(Scratch::new(self)?);
        }
        Ok(Experts {
            dev: self,
            scratch: self.experts.get().unwrap(),
            count: 0,
            previous: None,
        })
    }
}

pub enum Part<'a> {
    File(Packed<'a>),
    Cached(Matrix),
    Staged { key: Key, src: Buffer, offset: u64 },
}

// Each reader owns its upload arena until the six routes finish.
// A miss takes one contiguous mapped range for all three matrices.
impl Part<'_> {
    pub fn stage(belt: &mut wgpu::util::StagingBelt, parts: [Packed<'_>; 3]) -> [Part<'static>; 3] {
        use wgpu::BufferSize;
        let src = belt.allocate(
            BufferSize::new(EXPERT_BYTES as u64).unwrap(),
            BufferSize::new(wgpu::MAP_ALIGNMENT).unwrap(),
        );
        let mut start = 0;
        let mut view = src.get_mapped_range_mut();
        let [gate, up, down] = parts;
        let parts = [(gate, HIDDEN), (up, HIDDEN), (down, WIDTH)].map(|(packed, rows)| {
            let chunk = packed.chunk(0, rows);
            let offset = src.offset() + start as u64;
            for data in [chunk.data, chunk.scales.unwrap()] {
                let end = start + data.len();
                view.slice(start..end).copy_from_slice(data);
                start = end;
            }
            Part::Staged {
                key: chunk.key,
                src: src.buffer().clone(),
                offset,
            }
        });
        debug_assert_eq!(start, EXPERT_BYTES);
        drop(view);
        belt.finish();
        parts
    }
}

impl Device {
    // Use a distinct slot for each projection until submission. Resident
    // slots can be reused only after their old route has been evicted.
    fn staged_fp4(
        &self,
        enc: &mut CommandEncoder,
        job: usize,
        key: &Key,
        src: &Buffer,
        offset: u64,
    ) -> Result<Matrix> {
        let [rows, cols] = key.shape;
        let len = rows * cols / 2;
        let scale_len = rows * cols / 32;
        ensure!(
            job < 2 && key.bits == 4 && len + scale_len == EXPERT_BYTES / 3,
            "invalid staged FP4 matrix"
        );
        self.weights.borrow_mut().get_or_upload(
            key.clone(),
            (len + scale_len) as u64,
            |retain, recycle| {
                let (data, scales) = if let Some(m) = recycle {
                    (m.data, m.scales)
                } else if retain {
                    let new =
                        |bytes| try_storage(&self.gpu.raw_device, "DeepSeek resident FP4", bytes);
                    (new(len)?, new(scale_len)?)
                } else {
                    let mut slots = self.staging.borrow_mut();
                    if slots.len() <= job {
                        slots.resize_with(job + 1, Default::default);
                    }
                    let [a, b] = &mut slots[job];
                    (
                        self.streaming_slot(a, len)?,
                        self.streaming_slot(b, scale_len)?,
                    )
                };
                enc.copy_buffer_to_buffer(src, offset, &data, 0, len as u64);
                enc.copy_buffer_to_buffer(src, offset + len as u64, &scales, 0, scale_len as u64);
                Ok(Matrix {
                    data,
                    scales,
                    rows,
                    cols,
                    bits: 4,
                })
            },
        )
    }
}

impl<'a> Packed<'a> {
    pub fn expert(w: &Weights<'a>, id: Option<usize>) -> Result<[Self; 3]> {
        let name = id.map_or_else(
            || "ffn.shared_experts".into(),
            |i| format!("ffn.experts.{i}"),
        );
        let load = |part, shape| Self::load(w, &format!("{name}.w{part}"), shape, id.is_some());
        Ok([
            load(1, [HIDDEN, WIDTH])?,
            load(3, [HIDDEN, WIDTH])?,
            load(2, [WIDTH, HIDDEN])?,
        ])
    }
}

impl Experts<'_> {
    pub fn resident(&self, layer: usize, id: usize, weight: f32) -> Option<[Part<'static>; 3]> {
        if self.dev.dispatch_pause_ms != 0 {
            return None;
        }
        self.dev
            .weights
            .borrow_mut()
            .expert(layer, id, weight > 1.5 / 6.)
            .map(|values| values.map(Part::Cached))
    }

    pub fn routed(&mut self, id: usize, weight: f32, matrices: [Part<'_>; 3]) -> Result<()> {
        ensure!(
            self.count < 6
                && id < 384
                && self.previous.is_none_or(|prev| prev < id)
                && weight.is_finite(),
            "invalid ordered expert"
        );
        self.run(matrices, None, weight)?;
        self.previous = Some(id);
        self.count += 1;
        Ok(())
    }

    pub fn finish(self, w: &Weights<'_>, f: &math::Coefficients) -> Result<Vec<f32>> {
        ensure!(self.count == 6, "missing routed expert");
        let carry = super::carries_streams(w.layer + 1);
        let packed = self.run(
            Packed::expert(w, None)?.map(Part::File),
            Some((f, carry)),
            1.,
        )?;
        if carry {
            Ok(Vec::new())
        } else {
            super::transform::unpack_streams(&packed)
        }
    }

    fn run(
        &self,
        [gate, up, down]: [Part<'_>; 3],
        finish: Option<(&math::Coefficients, bool)>,
        weight: f32,
    ) -> Result<Vec<f32>> {
        let routed = finish.is_none();
        let paced = self.dev.dispatch_pause_ms != 0;
        // A pair of 768-row projections fits the paced work limit.
        let step = if paced { PAIR_ROWS } else { HIDDEN };
        // A complete FP4 matrix is only 5.98 MiB including scales.
        let whole = routed && !paced;
        let pair_rows = if whole { HIDDEN } else { PAIR_ROWS };
        for base in (0..HIDDEN).step_by(step) {
            let mut batch = Batch::new(self);
            if self.count == 0 && base == 0 {
                batch
                    .enc
                    .clear_buffer(&self.dev.output, 0, Some((WIDTH * 4) as u64));
            }
            for row in (base..base + step).step_by(pair_rows) {
                batch.project(
                    (&gate, row, pair_rows),
                    &self.dev.input,
                    &self.scratch.gate,
                    PROJECT,
                )?;
                batch.project(
                    (&up, row, pair_rows),
                    &self.dev.input,
                    &self.scratch.up,
                    PROJECT,
                )?;
            }
            if base + step == HIDDEN {
                batch.activate(weight);
            }
            batch.submit(None)?;
        }
        // Preserve separate projection dispatches and their scale tile
        // boundaries. The last batch expands the four updated streams.
        let step = if paced { 3 * CHUNK } else { WIDTH };
        let down_rows = if whole { WIDTH } else { CHUNK };
        for base in (0..WIDTH).step_by(step) {
            let mut batch = Batch::new(self);
            let end = WIDTH.min(base + step);
            for row in (base..end).step_by(down_rows) {
                batch.project(
                    (&down, row, down_rows),
                    &self.scratch.hidden,
                    &self.dev.output,
                    if routed { ADD } else { FINISH },
                )?;
            }
            let last = end == WIDTH;
            let values = batch.submit(if last { finish } else { None })?;
            if last {
                return Ok(values);
            }
        }
        unreachable!()
    }
}

struct Batch<'a> {
    dev: &'a Device,
    scratch: &'a Scratch,
    enc: CommandEncoder,
    jobs: usize,
    terms: usize,
    bytes: usize,
}

impl<'a> Batch<'a> {
    fn new(experts: &Experts<'a>) -> Self {
        let dev = experts.dev;
        Self {
            dev,
            scratch: experts.scratch,
            enc: dev
                .gpu
                .raw_device
                .create_command_encoder(&Default::default()),
            jobs: 0,
            terms: 0,
            bytes: 0,
        }
    }

    fn constants(&mut self, words: [u32; 4]) -> &'a Buffer {
        let slot = &self.scratch.params[self.jobs];
        self.dev
            .gpu
            .queue
            .write_buffer(slot, 0, bytemuck::bytes_of(&words));
        self.jobs += 1;
        slot
    }

    fn project(
        &mut self,
        (part, first, rows): (&Part<'_>, usize, usize),
        input: &Buffer,
        output: &Buffer,
        mode: u32,
    ) -> Result<()> {
        let m = match part {
            Part::File(packed) => self
                .dev
                .projection_weight(packed.chunk(first, rows), self.jobs)?,
            Part::Staged { key, src, offset } => {
                ensure!(
                    first == 0 && rows == key.shape[0],
                    "invalid staged projection range"
                );
                self.dev
                    .staged_fp4(&mut self.enc, self.jobs, key, src, *offset)?
            }
            Part::Cached(m) => {
                ensure!(
                    first == 0 && rows == m.rows,
                    "unexpected cached projection range"
                );
                m.clone()
            }
        };
        let cols = m.cols;
        self.terms += rows * cols;
        self.bytes += if m.bits == 4 {
            rows * cols / 32 * 17
        } else {
            rows * cols + rows * cols / 1024
        };
        let params = self.constants([cols as u32, first as u32, m.bits, mode]);
        self.dev.encode(
            &mut self.enc,
            if m.bits == 4 {
                &self.dev.expert_fp4
            } else {
                &self.dev.fixed
            },
            [input, &m.data, &m.scales, output, params],
            rows,
        );
        Ok(())
    }

    fn activate(&mut self, weight: f32) {
        let params = self.constants([weight.to_bits(), HIDDEN as u32, 0, 0]);
        let s = self.scratch;
        self.dev.encode(
            &mut self.enc,
            &self.dev.activate,
            [&s.gate, &s.up, &s.silu, &s.hidden, params],
            HIDDEN / 32,
        );
    }

    fn submit(mut self, finish: Option<(&math::Coefficients, bool)>) -> Result<Vec<f32>> {
        let size = if let Some((f, carry)) = finish {
            self.jobs += 1;
            self.dev.expand_ffn(&mut self.enc, f, carry)?
        } else {
            0
        };
        let (jobs, bytes, terms) = super::chunks::batch_limits(self.dev.dispatch_pause_ms != 0);
        ensure!(
            self.jobs <= jobs && self.bytes <= bytes && self.terms <= terms,
            "expert batch exceeds device work limits"
        );
        let mut work = self.dev.work.get();
        work.peak_projection_terms = work.peak_projection_terms.max(self.terms);
        self.dev.work.set(work);
        self.dev.submit(self.enc, self.jobs, size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Model the shader's exponent/threshold rule without using log2.
    fn quantize_group(values: &mut [f32]) {
        let peak = values.iter().fold(1e-4f32, |a, x| a.max(x.abs())).to_bits();
        let exponent = (peak >> 23) - 8 + u32::from(peak & 0x7fffff > 0x600000);
        let scale = f32::from_bits(exponent << 23);
        for v in values {
            let normalized = (*v / scale).clamp(-448., 448.);
            let power = ((normalized.to_bits() >> 23) & 255).max(121);
            let step = f32::from_bits((power - 3) << 23);
            *v = (normalized / step).round_ties_even() * step * scale;
        }
    }

    #[test]
    fn gate_lookup_and_activation_match_cpu_across_bf16() {
        let table = silu_table();
        let input: Vec<_> = (0..=u16::MAX)
            .map(|code| f32::from_bits(u32::from(code) << 16))
            .filter(|v| v.is_finite())
            .collect();
        for weight in [0.17325348, 1.] {
            for group in input.chunks_exact(32) {
                let up: Vec<_> = (0..32).map(|i| (i as f32 - 16.) * 0.75).collect();
                let mut expected = group.to_vec();
                math::activate_expert(&mut expected, &up, weight);
                let mut result: Vec<_> = group
                    .iter()
                    .zip(up)
                    .map(|(v, u)| {
                        let gate = table[(v.to_bits() >> 16) as usize];
                        math::bf(gate * u.clamp(-10., 10.) * weight)
                    })
                    .collect();
                quantize_group(&mut result);
                assert_eq!(result, expected);
            }
        }
    }

    #[test]
    fn quantization_at_scale_and_rounding_boundaries() {
        for peak in [0., 446., 448., 450.] {
            for e in -18..=2 {
                let mut row = [0.; 32];
                for (i, v) in [peak, 0.0009765625, 1.0625, 1.1875, -1.0625, -1.1875]
                    .iter()
                    .enumerate()
                {
                    row[i] = v * 2.0f32.powi(e);
                }
                let mut expected = row;
                math::quantize(&mut expected);
                quantize_group(&mut row);
                assert_eq!(row, expected);
            }
        }
    }

    #[test]
    fn integer_tiles_preserve_quantized_activations_and_fp4_signs() {
        let mut x = [0.; 96];
        for (i, v) in x[32..].iter_mut().enumerate() {
            *v = (i as f32 - 18.5) * if i < 32 { 0.0000008 } else { 9.75 };
        }
        math::quantize(&mut x);
        let packed = expert_input(&x);
        assert_eq!(&packed[..x.len()], &x);
        for tile in 0..3 {
            let unit = 2f32.powi(packed[2 * x.len() + tile] as i32);
            let mut sum = 0;
            let mut reference = 0.;
            for j in 0..32 {
                let i = 32 * tile + j;
                let q = packed[x.len() + i];
                assert_eq!(q.fract(), 0.);
                assert!(q.abs() <= 262144.);
                assert_eq!(q * unit, x[i]);
                let code = (j * 7) % 16;
                let m = ((0xc8643210u32 >> (4 * (code & 7))) & 15) as i32;
                sum += (q as i32) * if code & 8 == 0 { m } else { -m };
                let v = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][code & 7];
                reference += f64::from(x[i]) * if code & 8 == 0 { v } else { -v };
            }
            assert_eq!(reference, f64::from(sum) * f64::from(unit) * 0.5);
        }
        const {
            assert!(WIDTH / 32 <= 3 * 64 && HIDDEN / 32 <= 3 * 64);
        }
    }

    #[test]
    fn both_schedules_cover_every_row_and_fit_the_paced_or_unpaced_budget() {
        assert_eq!(WIDTH % CHUNK, 0);
        assert_eq!(HIDDEN % PAIR_ROWS, 0);
        for paced in [false, true] {
            let (max_jobs, max_bytes, max_terms) = super::super::chunks::batch_limits(paced);
            let pairs = if paced { 1 } else { HIDDEN / PAIR_ROWS };
            let down = if paced { 3 } else { WIDTH / CHUNK };
            assert!(pairs * 2 < max_jobs && down < max_jobs);
            for terms in [pairs * 2 * PAIR_ROWS * WIDTH, down * CHUNK * HIDDEN] {
                assert!(terms <= max_terms && terms + terms / 1024 <= max_bytes);
            }
        }
    }
}
