//! A single owner submits GPU work. HTTP handlers never wait for a target pass.
use super::*;
use portable_moe::qwen4::Admission;

fn admit(engine: &mut Engine, job: &Job) -> anyhow::Result<Option<usize>> {
    let messages = job
        .messages
        .iter()
        .map(|m| (m.role.as_str(), m.content.as_str()))
        .collect::<Vec<_>>();
    engine.admit(Admission {
        messages: &messages,
        session_id: job.session_id.as_deref(),
        cache_prompt: job.cache_prompt.unwrap_or(false),
        limit: job.max_tokens.unwrap_or(96).clamp(1, 4096) as usize,
        draft: job.draft.unwrap_or(DraftMode::Fixed(0)),
        cache_policy: job.cache_policy.unwrap_or_default(),
        expert_kernel: job.expert_kernel.unwrap_or_default(),
        cpu_expert_layers: job.cpu_expert_layers,
        draft_vocab: job.draft_vocab.unwrap_or_default(),
        verify_window: job.verify_window.unwrap_or_default(),
        profile: job.profile,
    })
}

fn archive(s: &mut State, mut run: Run) {
    run.elapsed_ms = Some(now_ms().saturating_sub(run.started));
    if run.slot.is_some() {
        finish(s, &run);
    }
    s.history.push_front(run);
    s.history.truncate(48);
}

fn publish(s: &mut State, engine: &mut Engine, drafts: &[DraftMode], error: Option<&str>) -> bool {
    let mut released = false;
    let mut i = 0;
    while i < s.running.len() {
        let run = &mut s.running[i];
        let slot = run.slot.unwrap();
        let report = engine.turn_report(slot).unwrap();
        render(&mut s.upstream, run, report, drafts[slot]);
        if run.cancelled || engine.turn_done(slot) || error.is_some() {
            run.error = error.map(str::to_owned);
            run.native = engine.finish_turn(slot, run.cancelled || error.is_some());
            let run = s.running.remove(i);
            archive(s, run);
            released = true;
        } else {
            i += 1;
        }
    }
    let native = s.native.as_mut().unwrap();
    native.pool = engine.pool_stats();
    native.layers = engine.layer_stats();
    native.cache_runtime = Some(engine.cache_runtime());
    s.upstream.busy_slots = Some(s.running.len());
    released
}

fn process(state: &Shared, engine: &mut Engine) {
    let mut drafts = vec![DraftMode::Fixed(0); engine.context_plan().running_slots];
    let mut blocked = None;
    loop {
        let mut s = state.lock().unwrap();
        if s.running.is_empty() && s.waiting.is_empty() {
            s.dispatching = false;
            return;
        }
        if s.running.iter().any(|r| r.cancelled) {
            publish(&mut s, engine, &drafts, None);
            blocked = None;
            continue;
        }
        if s.running.len() < drafts.len()
            && let Some(pending) = s.waiting.front()
            && Some(pending.run.id) != blocked
        {
            let id = pending.run.id;
            let job = pending.job.clone();
            drop(s);
            let result = admit(engine, &job);
            let mut s = state.lock().unwrap();
            // A queued cancellation can arrive while tokenization is running.
            if s.waiting.front().is_none_or(|p| p.run.id != id) {
                if let Ok(Some(slot)) = result {
                    engine.finish_turn(slot, true);
                    s.native.as_mut().unwrap().pool = engine.pool_stats();
                }
                continue;
            }
            if matches!(result, Ok(None)) {
                blocked = Some(id);
                continue;
            }
            let mut run = s.waiting.pop_front().unwrap().run;
            s.upstream.queued = Some(s.waiting.len() as u64);
            match result {
                Err(e) => {
                    run.error = Some(e.to_string());
                    archive(&mut s, run);
                }
                Ok(Some(slot)) => {
                    drafts[slot] = job.draft.unwrap_or(DraftMode::Fixed(0));
                    run.slot = Some(slot);
                    s.running.push(run);
                    publish(&mut s, engine, &drafts, None);
                }
                Ok(None) => unreachable!(),
            }
            continue;
        }
        drop(s);
        let error = engine.tick().err().map(|e| format!("{e:#}"));
        if publish(
            &mut state.lock().unwrap(),
            engine,
            &drafts,
            error.as_deref(),
        ) {
            blocked = None;
        }
    }
}

pub(in crate::console) fn dispatch(state: Shared, model: Model) {
    thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            process(&state, &mut model.lock().expect("native model lock"));
        }));
        if result.is_err() {
            let mut s = state.lock().unwrap_or_else(|p| p.into_inner());
            let running = std::mem::take(&mut s.running);
            let queued = std::mem::take(&mut s.waiting);
            for mut run in running.into_iter().chain(queued.into_iter().map(|p| p.run)) {
                run.error = Some(
                    "Native scheduler stopped after a runtime error. Reload the model.".into(),
                );
                archive(&mut s, run);
            }
            s.upstream.queued = Some(0);
            s.dispatching = false;
            s.engine.wanted = false;
        }
    });
}
