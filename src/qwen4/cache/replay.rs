//! Capture direct decode assignments and replay cache policies without GPU timing noise.
use super::*;
use crate::qwen4::{
    CacheLayout, DEFAULT_DIR, Engine, ExpertKernel, LAYERS, LoadOptions, PrefillKernel, SlotCount,
    VerifyWindow, bench::decode_cases,
};
use crate::qwen4::{device::storage, layout, routing::Router};
use serde::{Deserialize, Serialize};
use std::{env, fs::OpenOptions, io::Write, path::Path};

#[derive(Serialize, Deserialize)]
struct Trace {
    case: String,
    draft: usize,
    misses: u64,
    layers: Vec<Start>,
    steps: Vec<Step>,
}

#[derive(Serialize, Deserialize)]
struct Start {
    prompt: Vec<usize>,
    entries: Vec<Option<usize>>,
    used: Vec<u64>,
    heat: Vec<u32>,
}

#[derive(Serialize, Deserialize)]
struct Step {
    kept: usize,
    layers: Vec<Vec<usize>>,
}

// Recreate the actual cold prompt schedule before measuring decode.
// Keeping all rows of each verification batch together is essential:
// processing them one at a time would no longer pin the full set of hits.
fn cost(t: &Trace, layer: usize, capacity: usize) -> Result<u64> {
    let mut c = Cache::new(capacity);
    c.set_policy(CachePolicy::Adaptive);
    c.begin_request(false);
    let prompt = &t.layers[layer].prompt;
    for wave in c.schedule(prompt) {
        let ids: Vec<_> = wave.into_iter().map(|j| prompt[j]).collect();
        c.lookup(&ids, |_, _| {})?;
    }
    c.begin_decode();
    let before = c.misses;
    for step in &t.steps {
        let ids = &step.layers[layer];
        ensure!(ids.len().is_multiple_of(TOP) && c.fits_window(ids.len() / TOP));
        if ids.len() > TOP {
            c.observe(ids);
        }
        c.lookup(ids, |_, _| {})?;
        if ids.len() == TOP {
            c.finish_row(ids);
        }
    }
    Ok(c.misses - before)
}

#[test]
#[ignore = "offline calibration of layer capacities from fixed synthetic prompts"]
fn replay_decode_layout() -> Result<()> {
    let input = std::fs::read_to_string(env::var("MOE_DECODE_TRACE")?)?;
    let traces = input
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Trace>, _>>()?;
    ensure!(!traces.is_empty());
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(env::var("MOE_CURVE_FILE")?)?;
    writeln!(file, "case,draft,layer,previous,capacity,misses")?;
    for t in traces {
        let mut reference = 0;
        for i in 0..LAYERS {
            let old = t.layers[i].entries.len();
            reference += cost(&t, i, old)?;
            for cap in (96..=196).step_by(4) {
                let misses = cost(&t, i, cap)?;
                writeln!(file, "{},{},{i},{old},{cap},{misses}", t.case, t.draft)?;
            }
        }
        ensure!(
            reference == t.misses,
            "{} layout replay {reference} expected {}",
            t.case,
            t.misses
        );
        eprintln!("{} draft={} previous={reference}", t.case, t.draft);
    }
    Ok(())
}

impl Trace {
    fn replay(
        &self,
        shift: u32,
        prompt_scale: u32,
        reject_shift: u32,
        rank_shift: u32,
    ) -> Result<(u64, u64)> {
        let mut misses = 0;
        let mut compulsory = 0;
        ensure!(self.layers.len() == LAYERS);
        for (idx, start) in self.layers.iter().enumerate() {
            let mut c = Cache::new(start.entries.len());
            c.set_policy(CachePolicy::Adaptive);
            c.entries.clone_from(&start.entries);
            c.used.clone_from(&start.used);
            c.clock = *c.used.iter().max().unwrap();
            c.heat.copy_from_slice(&start.heat);
            for h in &mut c.heat {
                *h = *h * prompt_scale / 8;
            }
            let mut seen = [false; EXPERTS];
            for &e in c.entries.iter().flatten() {
                seen[e] = true;
            }
            for step in &self.steps {
                let ids = &step.layers[idx];
                ensure!(ids.len().is_multiple_of(TOP) && c.fits_window(ids.len() / TOP));
                ensure!(step.kept > 0 && step.kept * TOP <= ids.len());
                let mut scores = c.heat;
                for (t, row) in ids.chunks_exact(TOP).enumerate() {
                    for h in &mut scores {
                        *h -= h.div_ceil(1 << shift);
                    }
                    for (rank, &id) in row.iter().enumerate() {
                        if !seen[id] {
                            seen[id] = true;
                            compulsory += 1;
                        }
                        let add = if t < step.kept {
                            65536
                        } else {
                            65536 >> reject_shift
                        };
                        scores[id] += if rank >= 4 { add >> rank_shift } else { add };
                    }
                }
                // All used experts are pinned. Only the decay affects
                // the ordering of eligible victims on multi-row steps.
                if ids.len() > TOP {
                    c.heat = scores;
                }
                c.lookup(ids, |_, _| {})?;
                c.heat = scores;
            }
            misses += c.misses;
        }
        Ok((misses, compulsory))
    }
}

#[test]
#[ignore = "offline replay of captured expert requests"]
fn replay_decode_cache() -> Result<()> {
    let input = std::fs::read_to_string(env::var("MOE_DECODE_TRACE")?)?;
    ensure!(!input.is_empty());
    eprintln!(
        "cache_trial,case,draft,previous,compulsory,decay_shift,prompt_scale,reject_shift,rank_shift,misses"
    );
    for line in input.lines() {
        let t: Trace = serde_json::from_str(line)?;
        let (baseline, floor) = t.replay(5, 8, 0, 0)?;
        ensure!(
            baseline == t.misses,
            "{} replay {} expected {}",
            t.case,
            baseline,
            t.misses
        );
        for shift in [4, 5, 6, 7, 8] {
            for scale in [0, 1, 4, 8, 16, 32, 64] {
                for reject in [0, 1, 3, 17] {
                    if t.draft == 0 && reject != 0 {
                        continue;
                    }
                    for rank in [0, 1] {
                        let (misses, _) = t.replay(shift, scale, reject, rank)?;
                        eprintln!(
                            "cache_trial,{},{},{baseline},{floor},{shift},{scale},{reject},{rank},{misses}",
                            t.case, t.draft
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

fn load(slots: usize) -> Result<Engine> {
    let mut engine = Engine::load_configured(
        Path::new(DEFAULT_DIR),
        LoadOptions {
            short_windows: true,
            slots: SlotCount::Fixed(slots),
            cache_layout: CacheLayout::Profiled,
            prefill_kernel: PrefillKernel::F16,
            expert_kernel: ExpertKernel::Matrix,
            gpu_layers: LAYERS,
            dflash: true,
            ..Default::default()
        },
    )?
    .engine;
    engine.set_verify_window(VerifyWindow::Adaptive)?;
    Ok(engine)
}

// All work on the old pools finishes before rebinding. Keep exactly one
// set of pools and reuse the same model, draft and host-visible banks.
fn rebind(engine: &mut Engine, caps: [usize; LAYERS]) -> Result<()> {
    let graph = &engine.graph;
    graph.device.poll(wgpu::PollType::wait_indefinitely())?;
    let banks: Vec<_> = engine
        .layers
        .iter_mut()
        .map(|l| l.detach_pool(graph))
        .collect();
    graph.device.poll(wgpu::PollType::wait_indefinitely())?;
    let mut encoder = graph.encoder();
    for (i, (layer, bank)) in engine.layers.iter_mut().zip(banks).enumerate() {
        let scope = graph
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let pool = storage(&graph.device, "paired cache", caps[i] * EXPERT_BYTES);
        if let Some(e) = cubecl::future::block_on(scope.pop()) {
            anyhow::bail!("{e}");
        }
        encoder.clear_buffer(&pool, 0, None);
        layer.bind_pool(graph, &engine.weights, pool);
        layer.router = Some(Router::bind(graph, &engine.weights, i, &layer.pool, bank));
    }
    graph.queue.submit([encoder.finish()]);
    graph.device.poll(wgpu::PollType::wait_indefinitely())?;
    Ok(())
}

#[test]
#[ignore = "manual paired GPU measurements with the same total expert slots"]
fn compare_decode_layout() -> Result<()> {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(env::var("MOE_LAYOUT_TRIALS")?)?;
    let rounds = env::var("MOE_ROUNDS")
        .unwrap_or_else(|_| "4".into())
        .parse::<usize>()?;
    let slots = layout::LARGE_SLOTS;
    let previous = layout::original_profile(slots);
    let tuned = CacheLayout::Profiled.capacities(slots)?;
    let cases = env::var("MOE_CASE")
        .unwrap_or_else(|_| "primes,log,code,json,explain,zh,python,zh_math".into());
    let prompts: Vec<_> = decode_cases()
        .filter(|(c, _, _)| cases.split(',').any(|s| s == *c))
        .collect();
    ensure!(prompts.len() == cases.split(',').count() && rounds > 0);
    let mut engine = load(slots)?;
    let mut order = [("previous", previous), ("tuned", tuned)];
    let mut reference = std::collections::BTreeMap::new();
    for round in 0..=rounds {
        for (variant, caps) in order {
            rebind(&mut engine, caps)?;
            let bytes = engine.layers.iter().map(|l| l.pool.size()).sum::<u64>();
            ensure!(bytes == (slots * LAYERS * EXPERT_BYTES) as u64);
            for (case, prompt, limit) in &prompts {
                for draft in [7, 0] {
                    for (l, &cap) in engine.layers.iter_mut().zip(&caps) {
                        l.cache = Cache::new(cap);
                    }
                    engine.set_cache_policy(CachePolicy::Adaptive);
                    let wall = std::time::Instant::now();
                    let r = engine.generate(&[("user", prompt)], *limit, draft, |_, _| true)?;
                    let wait = std::time::Instant::now();
                    engine
                        .graph
                        .device
                        .poll(wgpu::PollType::wait_indefinitely())?;
                    let tail_ms = crate::qwen4::ms(wait);
                    let wall_ms = crate::qwen4::ms(wall);
                    let before = reference.entry((case, draft)).or_insert_with(|| {
                        (
                            r.tokens.clone(),
                            r.eos,
                            r.decode_windows,
                            r.accepted,
                            r.proposed,
                        )
                    });
                    ensure!(
                        *before
                            == (
                                r.tokens.clone(),
                                r.eos,
                                r.decode_windows,
                                r.accepted,
                                r.proposed
                            ),
                        "{case} draft {draft} output or workload mismatch"
                    );
                    ensure!(!r.cancelled && r.cached == 0 && r.decode_route_readbacks == 0);
                    ensure!(r.decode_uploaded_bytes == r.decode_misses * EXPERT_BYTES as u64);
                    let row = serde_json::json!({"case":case,"round":round,"variant":variant,"draft":draft,"capacity":caps.as_slice(),"bytes":bytes,"wall_ms":wall_ms,"tail_ms":tail_ms,"report":r});
                    writeln!(file, "{row}")?;
                    eprintln!(
                        "{case} draft={draft} {round} {variant} misses={} exact",
                        r.decode_misses
                    );
                }
            }
        }
        if round > 0 {
            order.reverse();
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Qwen4, DFlash 2 and the full set of GPU routing banks"]
fn trace_decode_cache() -> Result<()> {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(env::var("MOE_DECODE_TRACE")?)?;
    let slots = layout::LARGE_SLOTS;
    let mut engine = load(slots)?;
    rebind(&mut engine, layout::original_profile(slots))?;
    let cases = env::var("MOE_CASE").unwrap_or_else(|_| "primes,log,code,json,explain".into());
    for (case, prompt, cap) in decode_cases().filter(|(c, _, _)| cases.split(',').any(|s| s == *c))
    {
        for draft in [7, 0] {
            for l in &mut engine.layers {
                l.cache = Cache::new(l.pool.size() as usize / EXPERT_BYTES);
            }
            engine.set_cache_policy(CachePolicy::Adaptive);
            let mut trace = Trace {
                case: case.into(),
                draft,
                misses: 0,
                layers: vec![],
                steps: vec![],
            };
            let mut accepted = 0;
            let r = engine.generate(&[("user", &prompt)], cap, draft, |r, e| {
                if r.prefill_layer != 0 || r.processed != r.prompt_tokens {
                    return true;
                }
                if r.decode_rows == 0 {
                    trace.layers = e
                        .layers
                        .iter()
                        .map(|l| Start {
                            prompt: l.latest.clone(),
                            entries: l.cache.entries.clone(),
                            used: l.cache.used.clone(),
                            heat: l.cache.heat.to_vec(),
                        })
                        .collect();
                } else {
                    trace.steps.push(Step {
                        kept: 1 + r.accepted - accepted,
                        layers: e.layers.iter().map(|l| l.latest.clone()).collect(),
                    });
                    accepted = r.accepted;
                }
                true
            })?;
            ensure!(
                trace.layers.len() == LAYERS
                    && trace
                        .layers
                        .iter()
                        .all(|l| l.prompt.len() == r.prompt_tokens * TOP)
                    && trace.steps.len() == r.decode_windows.iter().sum::<usize>()
            );
            trace.misses = r.decode_misses;
            serde_json::to_writer(&mut file, &trace)?;
            writeln!(file)?;
            eprintln!(
                "{case} draft={draft} steps={} misses={}",
                trace.steps.len(),
                r.decode_misses
            );
        }
    }
    Ok(())
}
