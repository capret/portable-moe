//! Grouped decode microbenchmark. Keep a single pass across layers and
//! measure adjacent dispatches with in-pass Vulkan timestamps.
use super::*;
use crate::qwen4::{
    ContextSize, DEFAULT_DIR, Engine, KvCache, LAYERS, LoadOptions, PrefillKernel, SlotCount,
};
use std::{collections::BTreeMap, path::Path};

#[test]
#[ignore = "requires 24+ GiB VRAM, Vulkan timestamps, Qwen4 and DFlash"]
fn resident_timeline() -> Result<()> {
    let mut engine = Engine::load_configured(
        Path::new(DEFAULT_DIR),
        LoadOptions {
            slots: SlotCount::Fixed(EXPERTS),
            context: ContextSize::Fixed(2048),
            kv_cache: KvCache::Int8,
            prefill_kernel: PrefillKernel::F16,
            gpu_layers: LAYERS,
            dflash: true,
            short_windows: true,
            ..Default::default()
        },
    )?
    .engine;
    anyhow::ensure!(engine.layers.iter().all(|l| l.cache.permanent()));
    engine.generate(
        &[("user", "Write the first ten primes in ascending order.")],
        8,
        0,
        |_, _| true,
    )?;
    let device = &engine.graph.device;
    anyhow::ensure!(
        device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
    );
    let set = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("decode timeline"),
        ty: wgpu::QueryType::Timestamp,
        count: 2048,
    });
    let timestamps = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("timestamp resolve"),
        size: 2048 * 8,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut samples = BTreeMap::new();
    for n in [1, 4, 8] {
        engine.graph.verifying = n > 1;
        for _ in 0..=8 {
            engine.write_rows(&[13; 128], 32, n, 0, 0)?;
            let graph = &engine.graph;
            graph.write(BATCH_INFO, &[n as f32, 0., 0.]);
            let mut encoder = graph.encoder();
            let mut labels = Vec::new();
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                engine.expand_prompt.run(&mut pass, n, false);
                pass.write_timestamp(&set, 0);
                let mut record = |op: &Dispatch, count, tiled, label: &str| {
                    if op.enabled {
                        op.run(&mut pass, count, tiled);
                        labels.push(label.to_owned());
                        pass.write_timestamp(&set, labels.len() as u32);
                    }
                };
                for l in &engine.layers {
                    let plan = l.compact.as_ref().unwrap();
                    for (i, op) in plan.before(n > 1).iter().enumerate() {
                        let name = format!(
                            "{}-{}-{}",
                            if l.index % 4 == 3 { "att" } else { "rec" },
                            i,
                            op.name
                        );
                        record(op, n, true, &name);
                    }
                    for op in l.router.as_ref().unwrap().decode(n) {
                        record(op, n * TOP, false, op.name);
                    }
                    for op in l.direct_experts(graph, n) {
                        record(op, n * TOP, false, op.name);
                    }
                    for (i, op) in plan.shared.iter().enumerate() {
                        record(op, n, true, &format!("shared-{i}-{}", op.name));
                    }
                }
                for op in engine
                    .head
                    .mix
                    .iter()
                    .chain(&engine.head.logits)
                    .chain(&engine.head.selection)
                {
                    record(op, n, true, "head");
                }
            }
            let count = labels.len() + 1;
            encoder.resolve_query_set(&set, 0..count as u32, &timestamps, 0);
            graph.queue.submit([encoder.finish()]);
            let mut copy = graph.encoder();
            copy.copy_buffer_to_buffer(
                &timestamps,
                0,
                &graph.scratch,
                (graph.logits * 4) as u64,
                (count * 8) as u64,
            );
            let times = graph.read(copy, graph.logits, 1, count * 2, 1, &mut engine.profiler)?;
            let ticks: Vec<_> = times
                .chunks_exact(2)
                .map(|v| v[0].to_bits() as u64 | (v[1].to_bits() as u64) << 32)
                .collect();
            let mut by_name = BTreeMap::new();
            for (label, pair) in labels.into_iter().zip(ticks.windows(2)) {
                let us = pair[1].saturating_sub(pair[0]) as f64
                    * graph.queue.get_timestamp_period() as f64
                    * 0.001;
                *by_name.entry(label).or_insert(0.) += us;
            }
            by_name.insert("total".to_owned(), by_name.values().sum());
            for (k, v) in by_name {
                samples.entry((k, n)).or_insert_with(Vec::new).push(v);
            }
        }
    }
    for ((k, n), mut values) in samples {
        values.sort_by(f64::total_cmp);
        eprintln!("timeline {k} {n} {:.1}", values[values.len() / 2]);
    }
    Ok(())
}
