//! Optional host-visible expert banks for single-token steps and bounded
//! verification windows. Rust mirrors device assignments at the output readback.
use super::{
    LAYERS,
    cache::{Cache, EXPERT_BYTES, EXPERTS, GATE_BYTES, MAP_LEN, TOP},
    device::{BATCH, Builder, DeviceGraph, Dispatch, JOBS, RESULT, STRIDE, TARGET_ROWS},
    gguf::{Checkpoint, Q2K, Q4K},
    profile::{Profiler, ms},
    staging::{CHUNK, fill_bank},
};
use anyhow::{Result, ensure};
use std::time::Instant;
use wgpu::{Buffer, BufferDescriptor, BufferUsages, Features, PollType};

pub(super) const MAP_START: usize = 118000;
const _: () = assert!(MAP_START + LAYERS * MAP_LEN <= STRIDE);
const _: () = assert!(JOBS + TARGET_ROWS * TOP * 4 < RESULT - TARGET_ROWS * 128);
const GROUPS: usize = 128;
const BANK_BYTES: usize = EXPERT_BYTES * EXPERTS;

pub(super) struct Experts<'a>([(&'a [u8], usize); 3]);
impl<'a> Experts<'a> {
    pub fn load(weights: &'a Checkpoint, index: usize) -> Result<Self> {
        let tensor = |name: &str, shape: &[usize], kind| {
            weights.data(&format!("blk.{index}.ffn_{name}_exps.weight"), shape, kind)
        };
        Ok(Self([
            (tensor("gate", &[2048, 512, 256], Q2K)?, GATE_BYTES),
            (tensor("up", &[2048, 512, 256], Q2K)?, GATE_BYTES),
            (
                tensor("down", &[512, 2048, 256], Q4K)?,
                EXPERT_BYTES - 2 * GATE_BYTES,
            ),
        ]))
    }
    pub fn parts(&self, id: usize) -> [&'a [u8]; 3] {
        self.0.map(|(data, len)| &data[id * len..(id + 1) * len])
    }
}

pub(super) struct Router {
    pub ops: Vec<Dispatch>,
    pub window: Vec<Dispatch>,
    wide: Vec<Dispatch>,
    pub prompt: Option<super::prompt::Planner>,
    pub backing: Buffer,
}
impl Router {
    pub fn decode(&self, rows: usize) -> &[Dispatch] {
        match rows {
            1 => &self.ops,
            2..=BATCH => &self.window,
            _ => &self.wide,
        }
    }

    /// Pipeline two bounded upload chunks so CPU packing can overlap the
    /// previous copy. Drain both before releasing any layer's file views.
    pub(super) fn load_resident(
        graph: &DeviceGraph,
        weights: &Checkpoint,
        index: usize,
        pool: &Buffer,
    ) -> Result<()> {
        ensure!(
            pool.size() == BANK_BYTES as u64,
            "resident pool must fit all experts"
        );
        let experts = Experts::load(weights, index)?;
        let mut previous = None;
        let bytes = wgpu::BufferSize::new((CHUNK * EXPERT_BYTES) as u64).unwrap();
        let mut belt = wgpu::util::StagingBelt::new(graph.device.clone(), bytes.get());
        for first in (0..EXPERTS).step_by(CHUNK) {
            let mut encoder = graph.encoder();
            let dst = belt.allocate(bytes, wgpu::BufferSize::new(wgpu::MAP_ALIGNMENT).unwrap());
            encoder.copy_buffer_to_buffer(
                dst.buffer(),
                dst.offset(),
                pool,
                (first * EXPERT_BYTES) as u64,
                bytes.get(),
            );
            fill_bank(dst, &experts, first, CHUNK);
            belt.finish();
            let submitted = graph.queue.submit([encoder.finish()]);
            belt.recall();
            if let Some(index) = previous.replace(submitted) {
                graph.device.poll(PollType::Wait {
                    submission_index: Some(index),
                    timeout: None,
                })?;
            }
        }
        graph.device.poll(PollType::wait_indefinitely())?;
        Ok(())
    }

    pub fn load_bank(graph: &DeviceGraph, checkpoint: &Checkpoint, index: usize) -> Result<Buffer> {
        let device = &graph.device;
        ensure!(
            device
                .features()
                .contains(Features::MAPPABLE_PRIMARY_BUFFERS),
            "GPU routing requires mappable storage buffers"
        );
        ensure!(
            BANK_BYTES as u64
                <= device
                    .limits()
                    .max_storage_buffer_binding_size
                    .min(device.limits().max_buffer_size),
            "GPU routing requires a 312 MiB storage binding"
        );
        // MAP_READ requests host-cached memory on wgpu's Vulkan backend.
        // Mapping at creation without MAP_WRITE would allocate and clear
        // another full bank. Use the bounded pool upload pipeline instead.
        let allocation = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let backing = device.create_buffer(&BufferDescriptor {
            label: Some("Qwen4 host-visible expert bank"),
            size: BANK_BYTES as u64,
            usage: BufferUsages::MAP_READ
                | BufferUsages::STORAGE
                | BufferUsages::COPY_SRC
                | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if let Some(err) = cubecl::future::block_on(allocation.pop()) {
            anyhow::bail!(
                "allocating expert bank for layer {index} failed, reduce --gpu-route-layers ({err})"
            );
        }
        Self::load_resident(graph, checkpoint, index, &backing)?;
        Ok(backing)
    }

    pub fn bind(
        graph: &DeviceGraph,
        checkpoint: &Checkpoint,
        index: usize,
        pool: &Buffer,
        backing: Buffer,
    ) -> Self {
        let mut b = Builder {
            graph,
            checkpoint,
            state: pool,
            prefix: String::new(),
            ops: vec![],
        };
        let params = [
            (MAP_START + index * MAP_LEN) as u32,
            (RESULT + 1 + index * TOP) as u32,
            (EXPERT_BYTES / 4) as u32,
            GROUPS as u32,
        ];
        let (mut ops, mut window, mut wide) = if backing == graph.dummy {
            b.dispatch("route_resident", 1, None, params);
            (b.ops.clone(), b.ops.clone(), b.ops)
        } else {
            b.dispatch("route_one", 1, None, params);
            b.dispatch("fill_slots", GROUPS, Some(&backing), params);
            let ops = std::mem::take(&mut b.ops);
            b.dispatch("route_rows", 1, None, params);
            b.dispatch("plan_window", 1, None, params);
            b.ops.push(ops[1].clone());
            let window = std::mem::take(&mut b.ops);
            let mut wide = window.clone();
            let mut wide_params = params;
            wide_params[0] = super::prompt::map_offset(graph, index) as u32;
            b.dispatch("plan_wide", 1, None, wide_params);
            wide[1] = b.ops.pop().unwrap();
            (ops, window, wide)
        };
        if graph.short_windows() {
            for op in ops.iter_mut().chain(&mut window).chain(&mut wide) {
                op.select_route(graph, true, false);
            }
        }
        Self {
            ops,
            window,
            wide,
            prompt: (pool.size() as usize >= super::layout::MIN_POOL * EXPERT_BYTES).then(|| {
                super::prompt::Planner::new(
                    graph,
                    checkpoint,
                    &backing,
                    pool,
                    index,
                    EXPERT_BYTES / 4,
                )
            }),
            backing,
        }
    }
}

pub(super) fn commit(
    cache: &mut Cache,
    feedback: &[f32],
    profiler: &mut Profiler,
) -> Result<Vec<usize>> {
    let start = Instant::now();
    ensure!(
        (TOP..=TOP * TARGET_ROWS).contains(&feedback.len()) && feedback.len().is_multiple_of(TOP),
        "invalid GPU routing result length"
    );
    if feedback.len() > cache.capacity() {
        let ids = super::prompt::commit(cache, feedback, profiler)?;
        profiler.stats.routing_ms += ms(start);
        return Ok(ids);
    }
    ensure!(
        feedback
            .iter()
            .all(|v| (0.0..65536.0).contains(v) && v.fract() == 0.0),
        "invalid GPU routing result or nonfinite expert logits"
    );
    let ids: Vec<_> = feedback.iter().map(|&v| v as usize % EXPERTS).collect();
    let before = cache.misses;
    if ids.len() > TOP {
        cache.observe(&ids);
    }
    let slots = cache.lookup(&ids, |_, _| {})?;
    ensure!(
        slots
            .iter()
            .zip(feedback)
            .all(|(&slot, &value)| slot == value as usize / EXPERTS),
        "GPU and CPU expert cache slots diverged"
    );
    if ids.len() == TOP {
        cache.finish_row(&ids);
    }
    let fills = cache.misses - before;
    profiler.stats.gpu_fills += fills;
    profiler.stats.uploaded_bytes += fills * EXPERT_BYTES as u64;
    profiler.stats.routing_ms += ms(start);
    Ok(ids)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::{cache::route, device::storage};

    #[test]
    #[ignore = "local Q2_K shards and Vulkan"]
    fn overlap_weights_and_activations() -> Result<()> {
        use crate::qwen4::{DEFAULT_DIR, device::STRIDE};
        let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), true);
        let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
        let checkpoint = Checkpoint::open(std::path::Path::new(DEFAULT_DIR))?;
        let weights = Experts::load(&checkpoint, 0)?;
        let ids = [6, 3, 4, 0, 5, 1, 2, 7];
        let mut bank = Vec::new();
        for id in 0..TOP {
            for part in weights.parts(id) {
                bank.extend_from_slice(part);
            }
        }
        let backing = graph.upload("overlap test bank", &bank);
        let pool = storage(&graph.device, "overlap test pool", bank.len());
        let mut b = Builder {
            graph: &graph,
            checkpoint: &checkpoint,
            state: &pool,
            prefix: String::new(),
            ops: vec![],
        };
        b.dispatch(
            "fill_slots",
            GROUPS,
            Some(&backing),
            [0, 0, (EXPERT_BYTES / 4) as u32, GROUPS as u32],
        );
        b.state = &graph.dummy;
        b.dispatch("expert_gate_up", 512, Some(&pool), [0; 4]);
        b.dispatch("expert_down", 2048, Some(&pool), [0; 4]);
        let pair = Dispatch::decode_experts(&graph, &b.ops[1..]).unwrap();
        for rows in [1, 2, 8, 16, 24, 32] {
            let n = rows * TOP;
            let mut jobs = vec![0.; TARGET_ROWS * TOP * 4];
            for i in 0..n {
                jobs[3 * i] = i as f32;
                jobs[3 * i + 1] = (i % TOP) as f32;
                jobs[3 * TARGET_ROWS * TOP + i] = if i < TOP && i % 2 == 1 {
                    ids[i] as f32
                } else {
                    -1.
                };
            }
            graph.write(JOBS, &jobs);
            for i in 0..rows {
                let data = (0..2048)
                    .map(|k| ((i * 19 + k) % 101) as f32 / 101. - 0.5)
                    .collect::<Vec<_>>();
                graph.write(i * STRIDE + 25600, &data);
            }
            let mut expected = None;
            for mixed in [false, true] {
                // Even slots are hits and every later row duplicates row zero.
                for (i, &id) in ids.iter().enumerate() {
                    let range = id * EXPERT_BYTES..(id + 1) * EXPERT_BYTES;
                    let data = if i % 2 == 0 {
                        &bank[range]
                    } else {
                        &bank[..EXPERT_BYTES]
                    };
                    graph
                        .queue
                        .write_buffer(&pool, (i * EXPERT_BYTES) as u64, data);
                }
                let mut encoder = graph.encoder();
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    if mixed {
                        b.ops[0].overlap_gate(&graph, &mut pass, n);
                    } else {
                        b.ops[0].run(&mut pass, n, false);
                        pair[0].run(&mut pass, n, false);
                    }
                }
                let data = graph.read(encoder, 60000, STRIDE, TOP * 512, rows, &mut profiler)?;
                assert!(data.iter().all(|v| v.is_finite()));
                let bits = bytemuck::cast_slice::<f32, u32>(&data);
                if let Some(expected) = &expected {
                    assert!(
                        bits == expected,
                        "gate/up arithmetic changed for {rows} rows"
                    );
                } else {
                    expected = Some(bits.to_vec());
                }
                for (i, &id) in ids.iter().enumerate() {
                    let mut enc = graph.encoder();
                    enc.copy_buffer_to_buffer(
                        &pool,
                        (i * EXPERT_BYTES) as u64,
                        &graph.scratch,
                        (graph.logits * 4) as u64,
                        EXPERT_BYTES as u64,
                    );
                    let data =
                        graph.read(enc, graph.logits, 1, EXPERT_BYTES / 4, 1, &mut profiler)?;
                    assert!(
                        bytemuck::cast_slice::<f32, u8>(&data)
                            == &bank[id * EXPERT_BYTES..(id + 1) * EXPERT_BYTES]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn resident_routes_match_cpu() -> Result<()> {
        let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), true);
        let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
        let pool = storage(&graph.device, "test slots", 16);
        let index = LAYERS - 1;
        let router = Router::bind(
            &graph,
            &Checkpoint::default(),
            index,
            &pool,
            graph.dummy.clone(),
        );
        let mut cache = Cache::new(EXPERTS);
        cache.mark_resident();
        for n in [1, 2, 4, BATCH, TARGET_ROWS] {
            let mut expected = vec![];
            for row in 0..n {
                let scores: Vec<_> = (0..EXPERTS)
                    .map(|i| ((i * 13 + row * 17) % 49) as f32)
                    .collect();
                expected.extend(route(&scores)?);
                graph.write(row * STRIDE, &scores);
            }
            let ops = router.decode(n);
            assert_eq!(ops.len(), 1);
            let mut encoder = graph.encoder();
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                ops[0].run(&mut pass, n * TOP, false);
            }
            let end = RESULT + n * (1 + LAYERS * TOP);
            let data = graph.read(encoder, JOBS, 1, end - JOBS, 1, &mut profiler)?;
            let ids = commit(&mut cache, &data[data.len() - n * TOP..], &mut profiler)?;
            for (k, (id, probability)) in expected.into_iter().enumerate() {
                assert_eq!(ids[k], id);
                assert_eq!(&data[3 * k..3 * k + 2], &[k as f32, id as f32]);
                assert!((data[3 * k + 2] - probability).abs() < 1e-6);
            }
        }
        assert_eq!(cache.misses, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn gpu_window_matches_cpu_cache_and_weights() -> Result<()> {
        let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), true);
        for (rank, moves) in [(false, false), (true, false), (false, true), (true, true)] {
            check_gpu_window(&graph, rank, moves)?;
        }
        Ok(())
    }

    fn check_gpu_window(graph: &DeviceGraph, rank: bool, moves: bool) -> Result<()> {
        use crate::qwen4::{CachePolicy, device::BATCH_INFO};
        const WORDS: usize = 37;
        // Use a nonzero layer offset to check the compact result layout.
        const INDEX: usize = LAYERS - 1;
        let checkpoint = Checkpoint::default();
        let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
        let data: Vec<u32> = (0..EXPERTS * WORDS)
            .map(|i| 0x7f800001 + i as u32)
            .collect();
        let bank = graph.upload("routing test bank", bytemuck::cast_slice(&data));
        let pool = storage(&graph.device, "routing test pool", EXPERTS * WORDS * 4);
        let mut b = Builder {
            graph,
            checkpoint: &checkpoint,
            state: &pool,
            prefix: String::new(),
            ops: vec![],
        };
        let params = [
            MAP_START as u32,
            (RESULT + 1 + INDEX * TOP) as u32,
            WORDS as u32,
            1,
        ];
        b.dispatch("route_rows", 1, None, params);
        b.dispatch(
            if moves { "plan_window" } else { "plan_wide" },
            1,
            None,
            params,
        );
        b.dispatch("fill_slots", 1, Some(&bank), params);
        for op in &mut b.ops {
            op.select_route(graph, rank, moves);
        }
        for policy in [CachePolicy::Lru, CachePolicy::Adaptive] {
            for capacity in [16, 31, 64, 89, 128, 256] {
                let mut cpu = Cache::new(capacity);
                cpu.set_policy(policy);
                let mut gpu = cpu.clone();
                for step in 0..39 {
                    // Start with a cold, full-width grid, then repeat it
                    // with all slots resident. At 64 slots this exercises
                    // both ends of the packed move count (64 and zero).
                    let max_rows = (if moves { BATCH } else { TARGET_ROWS }).min(capacity / TOP);
                    let rows = if step < 2 {
                        max_rows
                    } else {
                        2 + step % (max_rows - 1)
                    };
                    let count = rows * TOP;
                    assert!(gpu.fits_window(rows));
                    assert!(!gpu.fits_window(capacity / TOP + 1));
                    let mut ids = Vec::new();
                    let mut probs = Vec::new();
                    for row in 0..rows {
                        let mut scores = [0.; EXPERTS];
                        // Include all ties, all distinct, repeated misses, late
                        // resident hits and rotating partial overlap.
                        let base = match step % 5 {
                            0 => 0,
                            1 => (row + 1) * TOP,
                            2 if row + 1 == rows => TOP,
                            2 => 128,
                            _ => (step * 17 + row * 3) % EXPERTS,
                        };
                        if step < 2 {
                            scores[row * TOP..(row + 1) * TOP].fill(1.);
                        } else if step % 5 == 0 {
                            for score in scores.iter_mut().step_by(2) {
                                *score = -0.0;
                            }
                        } else {
                            for k in 0..TOP {
                                scores[(base + k) % EXPERTS] = (k / 2 + 1) as f32 * 0.75;
                            }
                        }
                        for (id, p) in route(&scores)? {
                            ids.push(id);
                            probs.push(p);
                        }
                        if step == 38 && row + 1 == rows {
                            scores[255] = f32::NAN;
                        }
                        graph.write(row * STRIDE, &scores);
                    }
                    let mut map = [0.; EXPERTS + TARGET_ROWS * TOP];
                    gpu.routing_map(&mut map, rows);
                    graph.write(MAP_START, &map);
                    graph.write(BATCH_INFO, &[rows as f32, 0.]);
                    let mut encoder = graph.encoder();
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        for op in &b.ops {
                            op.run(&mut pass, count, false);
                        }
                    }
                    let copy = RESULT + TARGET_ROWS * (1 + LAYERS * TOP);
                    encoder.copy_buffer_to_buffer(
                        &pool,
                        0,
                        &graph.scratch,
                        (copy * 4) as u64,
                        pool.size(),
                    );
                    let result = graph.read(
                        encoder,
                        JOBS,
                        1,
                        copy - JOBS + EXPERTS * WORDS,
                        1,
                        &mut profiler,
                    )?;
                    let offset = RESULT - JOBS + (1 + INDEX * TOP) * rows;
                    let feedback = &result[offset..offset + count];
                    let actual = commit(&mut gpu, feedback, &mut profiler);
                    if step == 38 {
                        assert!(actual.is_err());
                        continue;
                    }
                    assert_eq!(actual?, ids);
                    assert_eq!(cpu.schedule(&ids).len(), 1);
                    let mut misses = vec![];
                    let slots = cpu.lookup(&ids, |id, _| misses.push(id))?;
                    match step {
                        0 => assert_eq!(misses.len(), count),
                        1 => assert!(misses.is_empty()),
                        _ => {}
                    }
                    let len = if moves {
                        assert_eq!(result[4 * TARGET_ROWS * TOP], misses.len() as f32);
                        misses.len()
                    } else {
                        count
                    };
                    let start = 3 * TARGET_ROWS * TOP;
                    let fills: Vec<_> = result[start..start + len]
                        .iter()
                        .filter(|&&v| v >= 0.)
                        .map(|&v| {
                            if moves {
                                v as usize % EXPERTS
                            } else {
                                v as usize
                            }
                        })
                        .collect();
                    assert_eq!(misses, fills);
                    assert_eq!(cpu, gpu);
                    for k in 0..count {
                        assert_eq!(result[3 * k], k as f32);
                        assert_eq!(result[3 * k + 1], slots[k] as f32);
                        assert!((result[3 * k + 2] - probs[k]).abs() < 1e-6);
                        let start = copy - JOBS + slots[k] * WORDS;
                        assert_eq!(
                            bytemuck::cast_slice::<f32, u32>(&result[start..start + WORDS]),
                            &data[ids[k] * WORDS..(ids[k] + 1) * WORDS]
                        );
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn gpu_routes_pin_hits_and_preserve_packed_words() -> Result<()> {
        let graph = DeviceGraph::with_short_windows(crate::gpu::Gpu::open(), true);
        for (rank, moves) in [(false, false), (true, false), (false, true), (true, true)] {
            check_gpu_single(&graph, rank, moves)?;
        }
        Ok(())
    }

    fn check_gpu_single(graph: &DeviceGraph, rank: bool, moves: bool) -> Result<()> {
        let mut profiler = Profiler::new(&graph.device, &graph.queue, true);
        let checkpoint = Checkpoint::default();
        // Tiny expert payloads include NaN bit patterns and a partial workgroup.
        const WORDS: usize = 517;
        let payload: Vec<u32> = (0..WORDS * EXPERTS)
            .map(|i| 0xff800001 + i as u32)
            .collect();
        let bank = graph.upload("test bank", bytemuck::cast_slice(&payload));
        let pool = storage(&graph.device, "test slots", TOP * WORDS * 4);
        let mut b = Builder {
            graph,
            checkpoint: &checkpoint,
            state: &pool,
            prefix: String::new(),
            ops: vec![],
        };
        let params = [MAP_START as u32, (RESULT + 1) as u32, WORDS as u32, 1];
        b.dispatch("route_one", 1, None, params);
        b.dispatch("fill_slots", 1, Some(&bank), params);
        for op in &mut b.ops {
            op.select_route(graph, rank, moves);
        }
        let mut cache = Cache::new(TOP);
        let mut scores = [0.; EXPERTS];
        for step in 0..4 {
            match step {
                0 => {}
                1 => {
                    scores[255] = 4.;
                    scores[42] = 3.;
                }
                2 => {} // all hits
                _ => scores[100..108].fill(9.),
            }
            let expected = route(&scores)?;
            let mut map = [0.; MAP_LEN];
            cache.routing_map(&mut map, 1);
            graph.write(MAP_START, &map);
            graph.write(0, &scores);
            let mut encoder = graph.encoder();
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for op in &b.ops {
                    op.run(&mut pass, TOP, false);
                }
            }
            let scratch = RESULT + 1 + TOP;
            encoder.copy_buffer_to_buffer(
                &pool,
                0,
                &graph.scratch,
                (scratch * 4) as u64,
                pool.size(),
            );
            let row = graph.read(
                encoder,
                JOBS,
                1,
                scratch - JOBS + TOP * WORDS,
                1,
                &mut profiler,
            )?;
            let feedback = &row[RESULT + 1 - JOBS..scratch - JOBS];
            let actual = commit(&mut cache, feedback, &mut profiler)?;
            for (k, (id, p)) in expected.into_iter().enumerate() {
                assert_eq!(actual[k], id);
                assert!((p - row[k * 3 + 2]).abs() < 1e-6);
                let slot = row[k * 3 + 1] as usize;
                let start = scratch - JOBS + slot * WORDS;
                assert_eq!(
                    bytemuck::cast_slice::<f32, u32>(&row[start..start + WORDS]),
                    &payload[id * WORDS..(id + 1) * WORDS]
                );
            }
        }
        assert_eq!(profiler.stats.gpu_fills, 18);
        scores[150] = f32::NAN;
        graph.write(0, &scores);
        let mut encoder = graph.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            b.ops[0].run(&mut pass, TOP, false);
        }
        let feedback = graph.read(encoder, RESULT + 1, 1, TOP, 1, &mut profiler)?;
        assert!(commit(&mut cache, &feedback, &mut profiler).is_err());
        Ok(())
    }
}
