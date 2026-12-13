use crate::qwen4::*;
use std::hash::{DefaultHasher, Hasher};
use wgpu::{BufferDescriptor, BufferUsages, MapMode, PollType};

// Test-only downloads include every journal and unused KV row. A matching
// answer alone could hide an accidental write to a different session.
fn fingerprints(engine: &Engine, slot: usize) -> Result<Vec<u64>> {
    let graph = &engine.graph;
    let pairs = graph.session_buffers.as_ref().unwrap();
    assert_eq!(pairs.len(), LAYERS + 5);
    let staging = graph.device.create_buffer(&BufferDescriptor {
        label: Some("test sequence state"),
        size: pairs.iter().map(|p| p[slot].size()).max().unwrap(),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut hashes = Vec::new();
    for pair in pairs {
        let src = &pair[slot];
        let mut encoder = graph.encoder();
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, src.size());
        graph.queue.submit([encoder.finish()]);
        let slice = staging.slice(..src.size());
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        graph.device.poll(PollType::wait_indefinitely())?;
        rx.recv()??;
        let mut hasher = DefaultHasher::new();
        hasher.write(&slice.get_mapped_range());
        hashes.push(hasher.finish());
        staging.unmap();
    }
    Ok(hashes)
}

fn compare(actual: &Report, reference: &Report) {
    assert_eq!(actual.tokens, reference.tokens);
    assert_eq!(actual.eos, reference.eos);
    assert_eq!(actual.cached, reference.cached);
    assert_eq!(actual.processed, reference.processed);
    assert_eq!(actual.proposed, reference.proposed);
    assert_eq!(actual.accepted, reference.accepted);
    eprintln!(
        "{} cached, {} processed, {}/{} accepted, output {:?}",
        actual.cached, actual.processed, actual.accepted, actual.proposed, actual.output
    );
}

#[test]
#[ignore = "local Qwen4 Q2_K, DFlash 2 and a matrix-capable AMD GPU with 16 GiB"]
fn alternating_chat_sessions() -> Result<()> {
    check_sessions(KvCache::F32)
}

#[test]
#[ignore = "local Qwen4 Q2_K, DFlash 2 and a matrix-capable AMD GPU with 16 GiB"]
fn alternating_half_kv_sessions() -> Result<()> {
    check_sessions(KvCache::F16)
}

fn check_sessions(kv_cache: KvCache) -> Result<()> {
    let loaded = Engine::load_for_chat(
        Path::new(DEFAULT_DIR),
        LoadOptions {
            kv_cache,
            slots: SlotCount::Fixed(143),
            cache_layout: CacheLayout::Profiled,
            prefill_kernel: PrefillKernel::F16,
            expert_kernel: ExpertKernel::Matrix,
            short_windows: true,
            gpu_layers: LAYERS,
            dflash: true,
            ..Default::default()
        },
    )?;
    let mut engine = loaded.engine;
    engine.set_cache_policy(CachePolicy::Adaptive);
    engine.set_verify_window(VerifyWindow::Adaptive)?;
    eprintln!(
        "{} extra bytes, {:?} headroom",
        engine.extra_session_bytes(),
        loaded.cache_plan.headroom_bytes
    );
    let a = [
        (
            "user",
            "List the first eight prime numbers in ascending order, separated by commas.",
        ),
        ("assistant", "2, 3, 5, 7, 11, 13, 17, 19"),
        ("user", "Now list the next eight in the same format."),
    ];
    let b = [
        ("user", "What is 19 + 23? Answer with the number."),
        ("assistant", "42"),
        (
            "user",
            "Now double that answer. Reply with just the new number.",
        ),
    ];
    for (da, db) in [(7, 7), (0, 7), (7, 0)] {
        let mut reference = Vec::new();
        for (turns, draft) in [(&a, da), (&b, db)] {
            let first = engine.generate_chat(&turns[..1], 40, draft, true, |_, _| true)?;
            assert!(first.eos);
            assert_eq!(first.output, turns[1].1);
            let next = engine.generate_chat(turns, 40, draft, true, |_, _| true)?;
            assert_eq!(next.cached, first.prompt_tokens + first.tokens.len());
            reference.extend([first, next]);
        }
        engine.sessions.clear();
        eprintln!("Alternating A draft {da}, B draft {db}");
        let first = engine.generate_chat_in(Some("a"), &a[..1], 40, da, true, |_, _| true)?;
        compare(&first, &reference[0]);
        let slot = usize::from(
            engine.layers[0].state == engine.graph.session_buffers.as_ref().unwrap()[0][1],
        );
        let check = da == 7 && db == 7;
        let before_a = if check {
            fingerprints(&engine, slot)?
        } else {
            vec![]
        };
        let second = engine.generate_chat_in(Some("b"), &b[..1], 40, db, true, |_, _| true)?;
        compare(&second, &reference[2]);
        if check {
            assert_eq!(before_a, fingerprints(&engine, slot)?);
        }
        let before_b = if check {
            fingerprints(&engine, 1 - slot)?
        } else {
            vec![]
        };
        let next_a = engine.generate_chat_in(Some("a"), &a, 40, da, true, |_, _| true)?;
        compare(&next_a, &reference[1]);
        if check {
            assert_eq!(before_b, fingerprints(&engine, 1 - slot)?);
        }
        let next_b = engine.generate_chat_in(Some("b"), &b, 40, db, true, |_, _| true)?;
        compare(&next_b, &reference[3]);
        assert_eq!(next_b.output, "84");
    }
    engine.generate_chat_in(Some("a"), &a[..1], 40, 7, true, |_, _| true)?;
    let stopped = engine.generate_chat_in(Some("b"), &b[..1], 40, 7, true, |_, _| false)?;
    assert!(stopped.cancelled);
    assert!(
        engine
            .generate_chat_in(Some("c"), &b, CONTEXT, 7, true, |_, _| true)
            .is_err()
    );
    let resumed = engine.generate_chat_in(Some("a"), &a, 40, 7, true, |_, _| true)?;
    assert!(resumed.cached > 0);
    let restarted = engine.generate_chat_in(Some("b"), &b, 40, 7, true, |_, _| true)?;
    assert_eq!(restarted.cached, 0);
    assert_eq!(restarted.output, "84");
    Ok(())
}
