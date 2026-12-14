//! GPU scheduling of prompt chunks and verification windows that may exceed
//! a layer's slot budget. The host checks assignments at the next readback.
#[cfg(test)]
use super::EXPERT_BYTES;
use super::{
    EXPERTS, LAYERS, MAX_PREFILL, TOP,
    cache::{Cache, PROMPT_MAP_LEN},
    device::{Builder, DeviceGraph, Dispatch, VOCAB},
    gguf::Checkpoint,
    layer::Layer,
    profile::{Profiler, Stage, ms},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::time::Instant;
use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoder};

pub(super) const MIN_SLOTS: usize = 64;

/// Selection of the multi-wave prompt scheduler. Single-token decode and
/// speculative verification have independent GPU paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PrefillRouting {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

impl std::str::FromStr for PrefillRouting {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            _ => anyhow::bail!("expected --prefill-routing auto|cpu|gpu"),
        }
    }
}

impl PrefillRouting {
    pub fn validate(self, layers: usize, slots: usize) -> Result<()> {
        ensure!(
            self != Self::Gpu || (layers > 0 && slots >= MIN_SLOTS),
            "--prefill-routing gpu requires --gpu-route-layers above zero and at least {MIN_SLOTS} slots"
        );
        Ok(())
    }
    pub(super) fn eligible(
        self,
        rows: usize,
        capacity: usize,
        all_matrix_layers: bool,
        resident: bool,
    ) -> bool {
        rows > super::BATCH
            && capacity >= MIN_SLOTS
            && match self {
                Self::Cpu => false,
                Self::Gpu => true,
                // The extra planning work can outweigh the waits on medium
                // warm batches. Long prompts require the corrected ranker
                // and a packed bank on every layer to opt in automatically.
                Self::Auto => {
                    rows < super::prefill::MIN_ROWS
                        || (all_matrix_layers && (rows >= 512 || resident))
                }
            }
    }
}

#[test]
fn prompt_routing_limits() {
    use PrefillRouting::{Auto, Cpu, Gpu};
    assert_eq!("auto".parse::<PrefillRouting>().unwrap(), Auto);
    assert!("other".parse::<PrefillRouting>().is_err());
    assert!(Gpu.validate(0, 64).is_err() && Gpu.validate(40, 63).is_err());
    assert!(Gpu.validate(1, 64).is_ok() && Auto.validate(0, 8).is_ok());
    for policy in [Auto, Cpu, Gpu] {
        assert!(!policy.eligible(8, 256, true, false));
        assert!(!policy.eligible(37, 63, false, false));
        assert!(!policy.eligible(614, 63, true, false));
    }
    assert!(!Cpu.eligible(37, 64, false, false));
    assert!(!Cpu.eligible(614, 64, true, false));
    assert!(Auto.eligible(9, 64, false, false) && Auto.eligible(63, 64, true, false));
    assert!(!Auto.eligible(64, 64, true, false));
    assert!(!Auto.eligible(511, 64, true, false));
    assert!(Auto.eligible(512, 64, true, false));
    assert!(Auto.eligible(64, 64, true, true));
    assert!(!Cpu.eligible(64, 64, true, true));
    assert!(!Auto.eligible(64, 64, false, true));
    assert!(!Auto.eligible(614, 64, false, false));
    assert!(Gpu.eligible(MAX_PREFILL, 64, false, false));
}

const fn max_waves(cap: usize, unique: usize) -> usize {
    1 + unique.saturating_sub(cap).div_ceil(cap.div_ceil(2))
}
pub(super) const WAVES: usize = max_waves(super::layout::MIN_POOL, EXPERTS);
// One fill, then gate/up and down for scalar, paired and single tiles.
const WORDS_PER_WAVE: usize = 7 * 3;
pub(super) const HEADER_WORDS: usize = 5;
pub(super) const MOVES: usize = HEADERS + WAVES * HEADER_WORDS;
pub(super) const HEADERS: usize = 2 * MAX_PREFILL * TOP;
pub(super) const FEEDBACK: usize = 16384;
const MAPS: usize = FEEDBACK + LAYERS * MAX_PREFILL * TOP;
const _: () = assert!(MOVES + 2 * EXPERTS <= FEEDBACK);
pub(super) const RANKS: usize = MAPS + LAYERS * PROMPT_MAP_LEN;
pub(super) const RANK_WORDS: usize = MAX_PREFILL * EXPERTS;
pub(super) const COUNT_WORDS: usize = MAX_PREFILL.div_ceil(32) * EXPERTS;
const _: () = assert!(RANKS + RANK_WORDS + COUNT_WORDS + 3 * EXPERTS <= (super::BATCH - 1) * VOCAB);

pub(super) struct Planner {
    pub plan: Vec<Dispatch>,
    verify: Vec<Dispatch>,
    waves: Vec<Dispatch>,
    resident: bool,
    args: Buffer,
}

// rank_prompt uses a small polynomial table for ordinary gaps. For wide
// matrix prompts a single 1-ulp difference can change later expert choices.
// Index only rounding boundaries and exceptions to the host expf, using the
// same math library as cache::route. Bucket by the high bits of the gap.
fn append_exp_corrections(table: &mut Vec<u32>) {
    const FIRST: u32 = 0x3300_0000; // 2^-25, smaller gaps round to exp = 1
    const END: u32 = 80f32.to_bits();
    const SHIFT: u32 = 12;
    let bins: Vec<_> = (FIRST >> SHIFT..END >> SHIFT)
        .into_par_iter()
        .map(|bin| {
            let mut entries = Vec::new();
            for bits in bin << SHIFT..(bin + 1) << SHIFT {
                let x = -f32::from_bits(bits);
                let host = x.exp();
                let precise = f64::from(x).exp();
                let ulp = host - f32::from_bits(host.to_bits() - 1);
                // Allow two thousandths of an ulp for the shader polynomial
                // and FP32 reassociation near a rounding boundary.
                if (precise - f64::from(host)).abs() >= 0.498 * f64::from(ulp) {
                    entries.extend([bits, host.to_bits()]);
                }
            }
            entries
        })
        .collect();
    let base = table.len();
    table.resize(base + bins.len() + 1, 0);
    for (i, entries) in bins.into_iter().enumerate() {
        table[base + i] = table.len() as u32;
        table.extend(entries);
    }
    table[base + ((END - FIRST) >> SHIFT) as usize] = table.len() as u32;
}

fn softmax_table(graph: &DeviceGraph, corrected: bool) -> Buffer {
    let mut table: Vec<_> = (0..=80 * 1024)
        .flat_map(|i| {
            let value = (-(i as f64) / 1024.).exp();
            let hi = value as f32;
            let ulp = f32::from_bits(hi.to_bits() + 1) - hi;
            [
                hi.to_bits(),
                (((value - hi as f64) / ulp as f64) as f32).to_bits(),
            ]
        })
        .collect();
    if corrected {
        append_exp_corrections(&mut table);
        #[cfg(test)]
        eprintln!("matrix prompt softmax table: {} bytes", table.len() * 4);
    }
    graph.upload("prompt softmax", bytemuck::cast_slice(&table))
}

impl Planner {
    pub fn new(
        graph: &DeviceGraph,
        checkpoint: &Checkpoint,
        bank: &Buffer,
        pool: &Buffer,
        index: usize,
        words: usize,
    ) -> Self {
        let args = graph.device.create_buffer(&BufferDescriptor {
            label: Some("prompt expert workgroup counts"),
            size: (WAVES * WORDS_PER_WAVE * 4) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut b = Builder {
            graph,
            checkpoint,
            state: &args,
            prefix: String::new(),
            ops: vec![],
        };
        let base = graph.logits + VOCAB;
        let params = [
            map_offset(graph, index) as u32,
            index as u32,
            words as u32,
            128,
        ];
        let weights = graph
            .prompt_weights
            .get_or_init(|| softmax_table(graph, graph.expert_matrices.is_some()));
        b.dispatch("rank_prompt", 1, Some(weights), [0; 4]);
        if bank == &graph.dummy {
            b.dispatch("resident_count", 1, None, params);
            b.dispatch("resident_plan", 1, None, params);
            b.dispatch("resident_scatter", 1, None, params);
        } else {
            b.dispatch("plan_prompt", 1, None, params);
        }
        let plan = std::mem::take(&mut b.ops);
        b.op("rank_grouped_window", 1);
        b.dispatch("plan_prompt", 1, None, params);
        let verify = std::mem::take(&mut b.ops);
        let capacity = pool.size() as usize / (words * 4);
        assert!((super::layout::MIN_POOL..=EXPERTS).contains(&capacity));
        let count = max_waves(capacity, EXPERTS);
        let resident = bank == &graph.dummy;
        for wave in 0..count {
            let mut p = params;
            p[0] = (base + HEADERS + wave * HEADER_WORDS) as u32;
            b.state = pool;
            b.dispatch("fill_prompt", 1, Some(bank), p);
            b.state = &graph.dummy;
            let projections = if graph.packed_experts() {
                ["packed_gate_up", "packed_down"]
            } else {
                ["prompt_gate_up", "prompt_down"]
            };
            for kernel in projections {
                b.dispatch(kernel, 1, Some(pool), p);
            }
        }
        Self {
            plan,
            verify,
            waves: b.ops,
            resident,
            args,
        }
    }
    pub fn plan_for(&self, verify: bool) -> &[Dispatch] {
        if verify { &self.verify } else { &self.plan }
    }
    pub fn run(
        &self,
        encoder: &mut CommandEncoder,
        profiler: &mut Profiler,
        rows: usize,
        matrices: Option<&super::expert_kernel::Matrices>,
    ) {
        let t = Instant::now();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            timestamp_writes: profiler.timestamps(Stage::Routed),
            ..Default::default()
        });
        let count = max_waves(super::layout::MIN_POOL, (rows * TOP).min(EXPERTS));
        for (w, ops) in self.waves.chunks_exact(3).take(count).enumerate() {
            let offset = |i: usize| ((w * WORDS_PER_WAVE + i * 3) * 4) as u64;
            if !self.resident {
                ops[0].indirect(&mut pass, &self.args, offset(0));
            }
            for (i, op) in ops[1..].iter().enumerate() {
                if !self.resident
                    && i == 0
                    && let Some(overlap) = matrices.and_then(|p| p.overlap.as_ref())
                {
                    ops[0].indirect_with(&mut pass, overlap, &self.args, offset(1));
                } else {
                    op.indirect(&mut pass, &self.args, offset(1 + i));
                }
                if let Some(pipes) = matrices {
                    op.indirect_with(&mut pass, &pipes.paired[i], &self.args, offset(3 + i));
                    op.indirect_with(&mut pass, &pipes.single[i], &self.args, offset(5 + i));
                }
            }
        }
        drop(pass);
        profiler.stats.recording_ms += ms(t);
    }
}

pub(super) fn map_offset(graph: &DeviceGraph, index: usize) -> usize {
    graph.logits + VOCAB + MAPS + index * PROMPT_MAP_LEN
}

// Reuse the prompt map region during wide verification. Each layer reads
// either a compact victim list or the full map for multiple upload waves.
pub fn prepare(graph: &DeviceGraph, layers: &[Layer], rows: usize) {
    // Both the resident prompt planner and the direct verification
    // kernel use identity slots. Neither consults heat or eviction maps.
    if layers.iter().all(|l| l.cache.permanent()) {
        return;
    }
    let mut maps = vec![0.; PROMPT_MAP_LEN * layers.len()];
    for (layer, map) in layers.iter().zip(maps.chunks_exact_mut(PROMPT_MAP_LEN)) {
        if graph.active_mask != 0 && layer.cache.fits_window(rows) {
            layer.cache.routing_map(map, rows);
        } else {
            layer.cache.prompt_map(map);
        }
    }
    graph.write(map_offset(graph, 0), &maps);
}

pub fn prepare_small(graph: &DeviceGraph, layers: &[Layer], rows: usize) {
    let mut map = [0.; PROMPT_MAP_LEN];
    for (i, l) in layers.iter().enumerate() {
        if !l.cache.fits_window(rows) {
            l.cache.prompt_map(&mut map);
            graph.write(map_offset(graph, i), &map);
        }
    }
}

pub fn commit(cache: &mut Cache, feedback: &[f32], profiler: &mut Profiler) -> Result<Vec<usize>> {
    let before = cache.misses;
    let ids = check_slots(cache, feedback, None)?;
    let fills = cache.misses - before;
    profiler.stats.gpu_fills += fills;
    profiler.stats.uploaded_bytes += fills * cache.stride as u64;
    Ok(ids)
}

fn check_slots(
    cache: &mut Cache,
    feedback: &[f32],
    mut mixed_fills: Option<&mut u64>,
) -> Result<Vec<usize>> {
    ensure!(
        feedback
            .iter()
            .all(|v| (0.0..65536.0).contains(v) && v.fract() == 0.0),
        "invalid GPU prompt routing result or nonfinite expert logits"
    );
    let ids: Vec<_> = feedback.iter().map(|v| *v as usize % EXPERTS).collect();
    for wave in cache.schedule(&ids) {
        let selections: Vec<_> = wave.iter().map(|&i| ids[i]).collect();
        let before = cache.misses;
        let slots = cache.lookup(&selections, |_, _| {})?;
        if let Some(total) = mixed_fills.as_deref_mut()
            && cache.misses > before
        {
            // Only waves with scalar gate work interleave down weights.
            let mut counts = [0usize; EXPERTS];
            for &id in &selections {
                counts[id] += 1;
            }
            if counts
                .iter()
                .any(|&n| (1..super::expert_kernel::MIN_ROWS).contains(&n))
            {
                *total += cache.misses - before;
            }
        }
        ensure!(
            wave.iter()
                .zip(slots)
                .all(|(&i, slot)| feedback[i] as usize / EXPERTS == slot),
            "GPU and CPU prompt expert slots diverged"
        );
    }
    Ok(ids)
}

pub fn finish(
    graph: &DeviceGraph,
    encoder: CommandEncoder,
    layers: &mut [Layer],
    rows: usize,
    outputs: usize,
    profiler: &mut Profiler,
) -> Result<Vec<u32>> {
    let values = graph.read_prompt(encoder, outputs, layers.len() * rows * TOP, profiler)?;
    let (ids, feedback) = values.split_at(outputs);
    ensure!(
        ids.iter().all(|&v| v >= 0. && v < VOCAB as f32),
        "nonfinite logits"
    );
    let start = Instant::now();
    let mixed = graph
        .prompt_matrices(rows)
        .is_some_and(|p| p.overlap.is_some());
    if rows >= super::prefill::MIN_ROWS && (layers.len() > 1 || mixed) {
        // Feedback for each layer is independent. Preserve all slot checks,
        // then combine the fill counts after workers finish.
        let (fills, interleaved, bytes) = layers
            .par_iter_mut()
            .zip(feedback.par_chunks_exact(rows * TOP))
            .map(|(layer, row)| -> Result<(u64, u64, u64)> {
                let before = layer.cache.misses;
                let mut interleaved = 0;
                layer.latest =
                    check_slots(&mut layer.cache, row, mixed.then_some(&mut interleaved))?;
                let fills = layer.cache.misses - before;
                Ok((fills, interleaved, fills * layer.cache.stride as u64))
            })
            .try_reduce(
                || (0, 0, 0),
                |(a, b, e), (c, d, f)| Ok((a + c, b + d, e + f)),
            )?;
        profiler.stats.interleaved_fills += interleaved;
        profiler.stats.gpu_fills += fills;
        profiler.stats.uploaded_bytes += bytes;
    } else {
        for (layer, row) in layers.iter_mut().zip(feedback.chunks_exact(rows * TOP)) {
            layer.latest = commit(&mut layer.cache, row, profiler)?;
        }
    }
    if graph.prompt_matrices(rows).is_some() {
        for layer in layers {
            // The planner assigns each expert to exactly one wave. Derive
            // its tile counts from verified IDs without an extra readback.
            use super::expert_kernel::{MIN_ROWS, ROWS};
            let mut counts = [0usize; EXPERTS];
            for &id in &layer.latest {
                counts[id] += 1;
            }
            for n in counts.into_iter().filter(|&n| n >= MIN_ROWS) {
                let tiles = n.div_ceil(ROWS) as u64;
                profiler.stats.expert_matrix_rows += n as u64;
                profiler.stats.expert_matrix_tiles += tiles;
                profiler.stats.expert_matrix_pairs += tiles / 2;
            }
        }
    }
    profiler.stats.routing_ms += ms(start);
    Ok(ids.iter().map(|&v| v as u32).collect())
}

#[test]
#[ignore = "requires Vulkan"]
fn prompt_probability_precision() -> Result<()> {
    check_probability_precision(false)?;
    check_probability_precision(true)
}

#[cfg(test)]
fn check_probability_precision(corrected: bool) -> Result<()> {
    use super::device::STRIDE;
    let graph = DeviceGraph::new(crate::gpu::Gpu::open());
    graph
        .prompt_weights
        .get_or_init(|| softmax_table(&graph, corrected));
    graph.write(super::device::BATCH_INFO + 2, &[u8::from(corrected) as f32]);
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let bank = graph.upload("test", &[0; 4]);
    let pool = graph.upload("test", &[0; super::layout::MIN_POOL * 4]);
    let planner = Planner::new(&graph, &Checkpoint::default(), &bank, &pool, 0, 1);
    let mut seed = 42u32;
    let mut mismatches = 0;
    let mut native = 0;
    let mut max_error = 0;
    for _ in 0..if corrected { 64 } else { 12 } {
        let mut expected = vec![];
        let rows = graph.prefill_limit;
        for row in 0..rows {
            let mut scores = [-32.; EXPERTS];
            for x in &mut scores[..TOP] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = seed as f32 / (1u32 << 29) as f32;
            }
            let a = super::cache::route(&scores)?;
            let mut p = a.map(|(i, _)| ((scores[i] - scores[a[0].0]) as f64).exp() as f32);
            let sum = p.iter().sum::<f32>();
            for i in 0..TOP {
                p[i] /= sum;
                expected.push((a[i], p[i]));
            }
            graph.write(row * STRIDE, &scores);
        }
        let mut encoder = graph.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            planner.plan[0].run(&mut pass, rows, false);
        }
        let data = graph.read(
            encoder,
            graph.logits + VOCAB,
            1,
            rows * TOP * 2,
            1,
            &mut profiler,
        )?;
        for (((id, cpu), precise), pair) in expected.into_iter().zip(data.chunks_exact(2)) {
            assert_eq!(pair[0] as usize, id);
            let err = pair[1].to_bits().abs_diff(precise.to_bits());
            max_error = max_error.max(err);
            mismatches += usize::from(err != 0);
            native += usize::from(cpu != pair[1]);
        }
    }
    eprintln!("Weights vs f64 rounded {mismatches} · vs CPU expf {native} · max ulps {max_error}");
    assert!(max_error <= 3);
    if corrected {
        assert_eq!(native, 0);
    }
    assert!(mismatches < graph.prefill_limit * TOP * 12 / 1000);
    Ok(())
}

#[test]
#[ignore = "requires a cooperative matrix Vulkan GPU and Qwen4 GGUF"]
fn interleaved_expert_parity() -> Result<()> {
    use super::{
        CachePolicy, DEFAULT_DIR, PrefillKernel,
        device::{BATCH_INFO, STRIDE, storage},
        expert_kernel::Matrices,
        gguf::Experts,
    };
    const ROWS: usize = 96;
    const CAP: usize = 44;
    const PARTS: usize = 64096;
    const MIX: usize = 25600;
    let graph = DeviceGraph::with_short_windows(PrefillKernel::Matrix.gpu()?, true);
    let pipes = Matrices::compile(&graph)?.interleaved(&graph)?;
    graph
        .prompt_weights
        .get_or_init(|| softmax_table(&graph, true));
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let checkpoint = Checkpoint::open(std::path::Path::new(DEFAULT_DIR))?;
    let experts = Experts::load(&checkpoint, 21)?;
    let mut weights = Vec::new();
    for id in 0..64 {
        for part in experts.parts(id) {
            weights.extend_from_slice(part);
        }
    }
    let bank = graph.upload("test expert bank", &weights);
    let base = graph.logits + VOCAB;
    let mut reference = Vec::new();
    for mixed in [false, true] {
        let mut matrices = pipes.clone();
        if !mixed {
            matrices.overlap = None;
        }
        let pool = storage(&graph.device, "test mixed transfers", CAP * EXPERT_BYTES);
        let planner = Planner::new(&graph, &checkpoint, &bank, &pool, 0, EXPERT_BYTES / 4);
        let mut cache = Cache::new(CAP);
        cache.set_policy(CachePolicy::Adaptive);
        let mut map = [0.; PROMPT_MAP_LEN];
        // Cold paired work, all hits, many single tiles across two waves,
        // then a mix of hits, misses and partial pairs.
        for step in 0..4 {
            cache.begin_request(false);
            cache.prompt_map(&mut map);
            graph.write(base + MAPS, &map);
            graph.write(BATCH_INFO, &[ROWS as f32, 0., if mixed { 2. } else { 1. }]);
            for t in 0..ROWS {
                let group = match step {
                    0 | 1 => usize::from(t == 0),
                    2 => t % 8,
                    _ if t < 17 => 7,
                    _ => (t / 11) % 8,
                };
                let mut scores = [0.; EXPERTS];
                scores[group * TOP..(group + 1) * TOP].fill(1.);
                graph.write(t * STRIDE, &scores);
                graph.write(t * STRIDE + MIX, &[(t + 1) as f32 / 128.; 2048]);
                graph.write(t * STRIDE + PARTS, &[f32::NAN; TOP * 2048]);
            }
            let mut encoder = graph.encoder();
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for op in planner.plan_for(ROWS <= super::BATCH) {
                    op.run(&mut pass, ROWS, false);
                }
            }
            planner.run(&mut encoder, &mut profiler, ROWS, Some(&matrices));
            let values = graph.read(encoder, PARTS, STRIDE, TOP * 2048, ROWS, &mut profiler)?;
            assert!(values.iter().all(|v| v.is_finite()));
            if mixed {
                assert!(
                    values
                        .iter()
                        .zip(&reference[step])
                        .all(|(a, b): (&f32, &f32)| a.to_bits() == b.to_bits()),
                    "gate/down output changed on step {step}"
                );
            } else {
                reference.push(values);
            }
            let feedback = graph.read(
                graph.encoder(),
                base + FEEDBACK,
                1,
                ROWS * TOP,
                1,
                &mut profiler,
            )?;
            let mut count = 0;
            check_slots(&mut cache, &feedback, mixed.then_some(&mut count))?;
            if mixed && step < 3 {
                assert_eq!(count, if step == 0 { 16 } else { 0 });
            }
            // Check every byte, including slots left resident for later requests.
            cache.prompt_map(&mut map);
            for id in cache.resident() {
                let offset = map[2 + id] as usize * EXPERT_BYTES;
                let mut encoder = graph.encoder();
                encoder.copy_buffer_to_buffer(
                    &pool,
                    offset as u64,
                    &graph.scratch,
                    0,
                    EXPERT_BYTES as u64,
                );
                let bytes = graph.read(encoder, 0, 1, EXPERT_BYTES / 4, 1, &mut profiler)?;
                assert!(
                    bytemuck::cast_slice::<f32, u8>(&bytes)
                        == &weights[id * EXPERT_BYTES..(id + 1) * EXPERT_BYTES],
                    "wrong expert {id} step {step}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn prompt_plan_matches_cpu() -> Result<()> {
    check_prompt_plan(false)?;
    check_prompt_plan(true)
}

#[cfg(test)]
fn check_prompt_plan(short_windows: bool) -> Result<()> {
    use super::{
        CachePolicy,
        cache::route,
        device::{BATCH_INFO, DOWN_COLUMNS, GATE_COLUMNS, JOBS, STRIDE, storage},
    };
    let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), short_windows);
    let (gate_groups, down_groups) = if graph.packed_experts() {
        (512 / GATE_COLUMNS, 2048 / DOWN_COLUMNS)
    } else {
        (512, 2048)
    };
    graph
        .prompt_weights
        .get_or_init(|| softmax_table(&graph, true));
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    const WORDS: usize = 37;
    const INDEX: usize = LAYERS - 1;
    let weights: Vec<u32> = (0..EXPERTS * WORDS)
        .map(|i| 0x7f800001 + i as u32)
        .collect();
    let bank = graph.upload("prompt test bank", bytemuck::cast_slice(&weights));
    let base = graph.logits + VOCAB;
    for (cap, permanent) in [44, 48, 52, 56, 64, 79, 128, 256]
        .into_iter()
        .map(|n| (n, false))
        .chain([(EXPERTS, true)])
    {
        let pool = storage(&graph.device, "prompt test pool", cap * WORDS * 4);
        let backing = if permanent {
            graph
                .queue
                .write_buffer(&pool, 0, bytemuck::cast_slice(&weights));
            &graph.dummy
        } else {
            &bank
        };
        let planner = Planner::new(&graph, &Checkpoint::default(), backing, &pool, INDEX, WORDS);
        for policy in [CachePolicy::Lru, CachePolicy::Adaptive] {
            let mut cache = Cache::new(cap);
            if permanent {
                cache.mark_resident();
            }
            cache.set_policy(policy);
            for (step, n) in [
                9,
                33,
                137,
                32,
                97,
                graph.prefill_limit,
                63,
                9,
                13,
                8,
                7,
                6,
                8,
                graph.prefill_limit,
                161,
            ]
            .into_iter()
            .enumerate()
            {
                cache.begin_request(step % 3 != 0);
                if n <= super::BATCH {
                    cache.begin_decode();
                }
                let mut cpu = cache.clone();
                let mut expected = vec![];
                let mut probs = vec![];
                let mut map = [0.; PROMPT_MAP_LEN];
                cache.prompt_map(&mut map);
                graph.write(base + MAPS + INDEX * PROMPT_MAP_LEN, &map);
                let matrix = matches!(step, 2 | 5 | 14);
                graph.write(
                    BATCH_INFO,
                    &[n as f32, (n - 1) as f32, u8::from(matrix) as f32],
                );
                for row in 0..n {
                    let mut scores = [0.; EXPERTS];
                    let first = match step {
                        0 => 0,
                        1 | 3 | 9 | 10 | 11 => row * TOP,
                        2 if row % 2 == 0 => 0,
                        14 if row < 96 => row / 12 * TOP,
                        6 => 7 * row,
                        _ => step * 7 + row * 23,
                    };
                    for k in 0..TOP {
                        scores[(first + k) % EXPERTS] = ((k / 2) + 1) as f32 * 0.75;
                    }
                    for (id, p) in route(&scores)? {
                        expected.push(id);
                        probs.push(p);
                    }
                    if step == 8 && row == 1 {
                        scores[5] = f32::INFINITY;
                    }
                    graph.write(row * STRIDE, &scores);
                }
                let mut encoder = graph.encoder();
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    for op in planner.plan_for(n <= super::BATCH) {
                        op.run(&mut pass, n, false);
                    }
                }
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    for w in 0..max_waves(cap, (n * TOP).min(EXPERTS)) {
                        planner.waves[w * 3].indirect(
                            &mut pass,
                            &planner.args,
                            (w * WORDS_PER_WAVE * 4) as u64,
                        );
                    }
                }
                let mut copy = JOBS + MAX_PREFILL * TOP * 3;
                encoder.copy_buffer_to_buffer(
                    &planner.args,
                    0,
                    &graph.scratch,
                    (copy * 4) as u64,
                    planner.args.size(),
                );
                copy += WAVES * WORDS_PER_WAVE;
                encoder.copy_buffer_to_buffer(
                    &pool,
                    0,
                    &graph.scratch,
                    (copy * 4) as u64,
                    pool.size(),
                );
                let data = graph.read(
                    encoder,
                    JOBS,
                    1,
                    copy - JOBS + cap * WORDS,
                    1,
                    &mut profiler,
                )?;
                let feedback = graph.read(
                    graph.encoder(),
                    if n <= super::BATCH {
                        super::device::RESULT + n + INDEX * n * TOP
                    } else {
                        base + FEEDBACK + INDEX * n * TOP
                    },
                    1,
                    n * TOP,
                    1,
                    &mut profiler,
                )?;
                let actual = commit(&mut cache, &feedback, &mut profiler);
                if step == 8 {
                    assert!(actual.is_err());
                    // Even a rejected dispatch can have overwritten weights.
                    // Match Engine::batch_with_progress before the next window.
                    cache.invalidate();
                    continue;
                }
                assert_eq!(actual?, expected);
                let args =
                    bytemuck::cast_slice::<f32, u32>(&data[MAX_PREFILL * TOP * 3..copy - JOBS]);
                let packed = if matrix {
                    graph.read(graph.encoder(), graph.logits, 1, VOCAB, 1, &mut profiler)?
                } else {
                    Vec::new()
                };
                let headers = graph.read(
                    graph.encoder(),
                    base + HEADERS,
                    1,
                    WAVES * HEADER_WORDS,
                    1,
                    &mut profiler,
                )?;
                let waves = cpu.schedule(&expected);
                let mut seen = vec![false; n * TOP];
                for (w, group) in waves.iter().enumerate() {
                    let ids = group.iter().map(|&i| expected[i]).collect::<Vec<_>>();
                    let before = cpu.misses;
                    let slots = cpu.lookup(&ids, |_, _| {})?;
                    let counts = &args[w * WORDS_PER_WAVE..];
                    let header = &headers[w * HEADER_WORDS..];
                    assert_eq!((cpu.misses - before) as u32, counts[1]);
                    let (scalar, pairs, singles) = if matrix {
                        let mut jobs = group
                            .iter()
                            .zip(&slots)
                            .map(|(&i, &slot)| [i as f32, slot as f32, probs[i]])
                            .collect();
                        let tiles = super::expert_kernel::Tiles::pack(&mut jobs, true);
                        (tiles.scalar, tiles.pairs, tiles.count - 2 * tiles.pairs)
                    } else {
                        (group.len(), 0, 0)
                    };
                    for (chunk, (width, size)) in counts[3..].chunks_exact(3).zip([
                        (gate_groups, scalar),
                        (down_groups, scalar),
                        (16, pairs),
                        (64, pairs),
                        (16, singles),
                        (64, singles),
                    ]) {
                        assert_eq!(chunk, [width, size as u32, 1]);
                    }
                    let mut check = |job: &[f32]| {
                        let i = job[0] as usize;
                        assert!(!seen[i]);
                        seen[i] = true;
                        let pos = group.iter().position(|&j| j == i).unwrap();
                        assert_eq!(job[1] as usize, slots[pos]);
                        assert!((job[2] - probs[i]).abs() < 1e-6);
                    };
                    for job in data[header[0] as usize * 3..].chunks_exact(3).take(scalar) {
                        check(job);
                    }
                    for (offset, width, count) in [(header[2], 32, pairs), (header[3], 16, singles)]
                    {
                        if count == 0 {
                            continue;
                        }
                        let start = offset as usize;
                        for tile in packed[start..start + width * 3 * count].chunks_exact(width * 3)
                        {
                            assert!(tile[0] >= 0.);
                            let mut padding = false;
                            for job in tile.chunks_exact(3) {
                                if job[0] < 0. {
                                    padding = true;
                                    continue;
                                }
                                assert!(!padding);
                                assert_eq!(job[1], tile[1]);
                                check(job);
                            }
                        }
                    }
                }
                assert!(seen.iter().all(|&x| x));
                assert_eq!(cpu, cache);
                let mut after = [0.; PROMPT_MAP_LEN];
                cache.prompt_map(&mut after);
                for id in cache.resident() {
                    let word = copy - JOBS + after[2 + id] as usize * WORDS;
                    assert_eq!(
                        bytemuck::cast_slice::<f32, u32>(&data[word..word + WORDS]),
                        &weights[id * WORDS..(id + 1) * WORDS],
                        "capacity={cap} step={step} id={id} policy={policy:?}"
                    );
                }
            }
        }
    }
    Ok(())
}
