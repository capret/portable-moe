//! Incremental MoE. Keep the activation, gate/up projections and ordered
//! expert sum on the device. The shared expert passes the sum directly to stream expansion.
use super::{CHUNK, Device, Packed, chunks::Chunk, try_storage};
use crate::deepseek::{WIDTH, math, weights::Weights};
use anyhow::{Result, ensure};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoder};

const HIDDEN: usize = 2304;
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
            hidden: try_storage(gpu, "expert FP8 activation", HIDDEN * 4)?,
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

impl Device {
    pub fn experts(&self, input: &[f32]) -> Result<Experts<'_>> {
        ensure!(
            input.len() == WIDTH
                && input
                    .iter()
                    .all(|v| v.is_finite() && v.to_bits() & 65535 == 0),
            "invalid expert activation"
        );
        if self.experts.get().is_none() {
            let _ = self.experts.set(Scratch::new(self)?);
        }
        self.gpu
            .queue
            .write_buffer(&self.input, 0, bytemuck::cast_slice(input));
        Ok(Experts {
            dev: self,
            scratch: self.experts.get().unwrap(),
            count: 0,
            previous: None,
        })
    }
}

impl Experts<'_> {
    pub fn routed(&mut self, w: &Weights<'_>, id: usize, weight: f32) -> Result<()> {
        ensure!(
            self.count < 6
                && id < 384
                && self.previous.is_none_or(|prev| prev < id)
                && weight.is_finite(),
            "invalid ordered expert"
        );
        self.run(w, &format!("ffn.experts.{id}"), None, weight)?;
        self.previous = Some(id);
        self.count += 1;
        Ok(())
    }

    pub fn finish(self, w: &Weights<'_>, f: &math::Coefficients) -> Result<Vec<f32>> {
        ensure!(self.count == 6, "missing routed expert");
        self.run(w, "ffn.shared_experts", Some(f), 1.)
    }

    fn run(
        &self,
        w: &Weights<'_>,
        name: &str,
        finish: Option<&math::Coefficients>,
        weight: f32,
    ) -> Result<Vec<f32>> {
        let routed = finish.is_none();
        let gate = Packed::load(w, &format!("{name}.w1"), [HIDDEN, WIDTH], routed)?;
        let up = Packed::load(w, &format!("{name}.w3"), [HIDDEN, WIDTH], routed)?;
        let down = Packed::load(w, &format!("{name}.w2"), [WIDTH, HIDDEN], routed)?;
        let paced = self.dev.dispatch_pause_ms != 0;
        // A pair of 768-row projections fits the paced work limit.
        let step = if paced { PAIR_ROWS } else { HIDDEN };
        for base in (0..HIDDEN).step_by(step) {
            let mut batch = Batch::new(self);
            if self.count == 0 && base == 0 {
                batch
                    .enc
                    .clear_buffer(&self.dev.output, 0, Some((WIDTH * 4) as u64));
            }
            for row in (base..base + step).step_by(PAIR_ROWS) {
                batch.project(
                    gate.chunk(row, PAIR_ROWS),
                    &self.dev.input,
                    &self.scratch.gate,
                    PROJECT,
                )?;
                batch.project(
                    up.chunk(row, PAIR_ROWS),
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
        // boundaries. The last batch returns the four updated streams.
        let step = if paced { 3 * CHUNK } else { WIDTH };
        for base in (0..WIDTH).step_by(step) {
            let mut batch = Batch::new(self);
            let end = WIDTH.min(base + step);
            for row in (base..end).step_by(CHUNK) {
                batch.project(
                    down.chunk(row, CHUNK),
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
        chunk: Chunk<'_>,
        input: &Buffer,
        output: &Buffer,
        mode: u32,
    ) -> Result<()> {
        let [rows, cols] = chunk.key.shape;
        self.terms += rows * cols;
        self.bytes += chunk.data.len() + chunk.scales.map_or(0, <[u8]>::len);
        let params = self.constants([cols as u32, chunk.key.first as u32, chunk.key.bits, mode]);
        let m = self.dev.weight(chunk.key, chunk.data, chunk.scales)?;
        self.dev.encode(
            &mut self.enc,
            &self.dev.fixed,
            [input, &m.data, &m.scales, output, params],
            rows,
        );
        Ok(())
    }

    fn activate(&mut self, weight: f32) {
        let params = self.constants([weight.to_bits(), 0, 0, 0]);
        let s = self.scratch;
        self.dev.encode(
            &mut self.enc,
            &self.dev.activate,
            [&s.gate, &s.up, &s.silu, &s.hidden, params],
            HIDDEN / 32,
        );
    }

    fn submit(mut self, finish: Option<&math::Coefficients>) -> Result<Vec<f32>> {
        let size = if let Some(f) = finish {
            self.jobs += 1;
            self.dev.expand_ffn(&mut self.enc, f)?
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
