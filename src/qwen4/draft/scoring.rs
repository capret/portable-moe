//! Optional draft head execution. Two compatible blocks reuse one Q8 weight
//! load. The GPU selector can also handle an unpaired tail or a single chat.
use super::*;
use crate::qwen4::device::storage;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DraftHead {
    #[default]
    Separate,
    Paired,
    Gpu,
}

impl std::str::FromStr for DraftHead {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "separate" => Ok(Self::Separate),
            "paired" => Ok(Self::Paired),
            "gpu" => Ok(Self::Gpu),
            _ => anyhow::bail!("expected --draft-head separate, paired or gpu"),
        }
    }
}

impl Engine {
    pub fn draft_head(&self) -> Option<DraftHead> {
        self.drafter.as_ref().map(|d| d.scoring)
    }

    /// Return the resolved mode. When there is insufficient GPU room for
    /// both codebooks, the same proposals can be selected on the host.
    pub fn set_draft_head(&mut self, mode: DraftHead) -> Result<DraftHead> {
        let future = if self.graph.pages.is_some() {
            self.graph.context.attention_reserve_bytes
        } else {
            0
        };
        self.configure_draft_head(mode, future)
    }

    pub(in crate::qwen4) fn configure_draft_head(
        &mut self,
        mode: DraftHead,
        future: u64,
    ) -> Result<DraftHead> {
        let draft = self
            .drafter
            .as_mut()
            .context("draft scoring needs DFlash 2")?;
        if mode == DraftHead::Gpu && draft.gpu_walk.is_none() {
            draft.gpu_walk = draft.selector.upload(&self.graph, &self.weights, future);
        }
        if mode != DraftHead::Gpu {
            draft.gpu_walk = None;
        }
        draft.scoring = if mode == DraftHead::Gpu && draft.gpu_walk.is_none() {
            DraftHead::Paired
        } else {
            mode
        };
        Ok(draft.scoring)
    }
}

const CODEBOOK_BYTES: usize = VOCAB * RANK * 2;

fn fits_selector(limit: u64, available: Option<u64>, future: u64) -> bool {
    let bytes = CODEBOOK_BYTES as u64;
    limit >= bytes
        && available
            .is_none_or(|free| free.saturating_sub(future) >= 2 * bytes + crate::qwen4::budget::PAD)
}

impl Selector {
    fn upload(
        &self,
        graph: &DeviceGraph,
        checkpoint: &Checkpoint,
        future: u64,
    ) -> Option<Dispatch> {
        let bytes = CODEBOOK_BYTES;
        let limits = graph.device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let available = crate::gpu::Gpu::open()
            .memory_budget()
            .map(|m| m.available());
        if !fits_selector(limit, available, future) {
            return None;
        }
        let scope = graph
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let prev = storage(&graph.device, "DFlash predecessor", bytes);
        let next = storage(&graph.device, "DFlash successor", bytes);
        if cubecl::future::block_on(scope.pop()).is_some() {
            return None;
        }
        for (buffer, host) in [(&prev, &self.previous), (&next, &self.next)] {
            graph
                .queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(host));
            graph.queue.submit([]);
            graph
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .ok()?;
        }
        let mut b = Builder {
            graph,
            checkpoint,
            state: &next,
            prefix: String::new(),
            ops: vec![],
        };
        b.dispatch("draft_walk", 1, Some(&prev), [0; 4]);
        b.ops.pop()
    }
}

impl DFlash {
    #[cfg(test)]
    pub fn test_scoring(&mut self, mode: DraftHead) {
        assert!(self.gpu_walk.is_some());
        self.scoring = mode;
    }

    pub fn read_words(&self) -> usize {
        if self.scoring == DraftHead::Gpu {
            WALK_WORDS
        } else {
            READ_WORDS
        }
    }

    fn pairable(&self, graph: &DeviceGraph, inputs: &[DraftInput<'_>]) -> bool {
        self.scoring != DraftHead::Separate
            && inputs.len() >= 2
            && graph
                .pages
                .as_ref()
                .is_some_and(|p| p.target_capacity >= 2 * BATCH)
            && inputs[0].shortlist.is_some() == inputs[1].shortlist.is_some()
    }

    pub fn pair_count(&self, graph: &DeviceGraph, mut inputs: &[DraftInput<'_>]) -> usize {
        let mut pairs = 0;
        while !inputs.is_empty() {
            let pair = self.pairable(graph, inputs);
            pairs += usize::from(pair);
            inputs = &inputs[1 + usize::from(pair)..];
        }
        pairs
    }

    pub(super) fn score(
        &self,
        graph: &DeviceGraph,
        head: &Head,
        mut encoder: CommandEncoder,
        inputs: &mut [DraftInput<'_>],
    ) -> Result<Vec<Proposal>> {
        let words = self.read_words();
        let mut i = 0;
        while i < inputs.len() {
            let pair = self.pairable(graph, &inputs[i..]);
            let count = 1 + usize::from(pair);
            let group = &mut inputs[i..i + count];
            let mut rows = None;
            let compact = group[0].shortlist.is_some();
            if pair && compact {
                rows = Some(
                    self.reduced
                        .prepare_pair(graph, &mut encoder, group, i == 0)?,
                );
            } else if let Some(list) = group[0].shortlist.as_deref_mut() {
                if i == 0 {
                    self.reduced.prepare(graph, list, group[0].committed)?;
                } else {
                    self.reduced
                        .stage_map(graph, &mut encoder, list, group[0].committed)?;
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                self.pack[i].run(&mut pass, BATCH * count, false);
                if pair {
                    self.reduced.score_pair(&mut pass, rows);
                } else if let Some(list) = group[0].shortlist.as_deref() {
                    self.reduced.score(&mut pass, list);
                } else {
                    head.score_draft(&mut pass);
                }
                if !compact {
                    for op in &self.candidates {
                        op.run(&mut pass, PROPOSALS * count, false);
                    }
                }
                if self.scoring == DraftHead::Gpu {
                    self.gpu_walk.as_ref().unwrap().run(&mut pass, count, false);
                }
            }
            for j in 0..count {
                let offset = if self.scoring == DraftHead::Gpu {
                    BATCH * VOCAB - WALK_WORDS - 1
                } else {
                    PACKED
                };
                graph.stage_read(
                    &mut encoder,
                    graph.logits + j * BATCH * VOCAB + offset,
                    (i + j) * words,
                    words,
                );
            }
            i += count;
        }
        let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
        let data = graph.finish_read(encoder, inputs.len() * words * 4, &mut profiler)?;
        inputs
            .iter()
            .zip(data.chunks_exact(words))
            .map(|(input, block)| {
                if self.scoring == DraftHead::Gpu {
                    unpack(block)
                } else {
                    self.selector.walk(block, *input.committed.last().unwrap())
                }
            })
            .collect()
    }
}

fn unpack(block: &[f32]) -> Result<Proposal> {
    ensure!(
        block.len() == WALK_WORDS,
        "incomplete draft selector result"
    );
    let mut proposal = Proposal {
        ids: [0; PROPOSALS],
        confidence: [0.; PROPOSALS],
    };
    for (i, pair) in block.chunks_exact(2).enumerate() {
        let token = pair[0] as u32;
        ensure!(
            token < VOCAB as u32 && token as f32 == pair[0] && (0.0..=1.0).contains(&pair[1]),
            "invalid GPU draft selection"
        );
        proposal.ids[i] = token;
        proposal.confidence[i] = pair[1];
    }
    Ok(proposal)
}

#[test]
fn selector_respects_binding_limit_and_memory_reservations() {
    let bytes = CODEBOOK_BYTES as u64;
    let free = 2 * bytes + crate::qwen4::budget::PAD + 1024;
    assert!(fits_selector(bytes, Some(free), 1024));
    assert!(!fits_selector(bytes - 1, Some(free), 0));
    assert!(!fits_selector(bytes, Some(free), 1025));
    assert!(!fits_selector(bytes, Some(0), 1024));
    assert!(fits_selector(bytes, None, 1024));
}

#[test]
#[ignore = "Vulkan adapter and local Qwen4 GGUF metadata"]
fn paired_map_gpu_isolation() -> Result<()> {
    use crate::qwen4::{
        CONTEXT, ContextPlan, DEFAULT_DIR, KvCache,
        draft_vocab::{HEADER, capacity},
    };
    let gpu = crate::gpu::Gpu::open();
    let mut plan = ContextPlan::fixture(gpu, KvCache::F32, CONTEXT);
    plan.running_slots = 2;
    let graph = DeviceGraph::configured(gpu, false, KvCache::F32, plan, true);
    ensure!(graph.pages.as_ref().unwrap().target_capacity >= 2 * BATCH);
    let checkpoint = Checkpoint::open(Path::new(DEFAULT_DIR))?;
    let mut map = vec![0f32; HEADER];
    map[0] = 18.;
    // Sixteen shared IDs, followed by one private ID per chat.
    map.extend((0..16).map(|id| (id + (3 << 18)) as f32));
    map.extend([(16 + (1 << 18)) as f32, (17 + (2 << 18)) as f32]);
    let table = storage(&graph.device, "union test", map.len() * 4);
    graph
        .queue
        .write_buffer(&table, 0, bytemuck::cast_slice(&map));
    let mut b = Builder {
        graph: &graph,
        checkpoint: &checkpoint,
        state: &table,
        prefix: String::new(),
        ops: vec![],
    };
    let select = candidate_plan(&mut b, true)?;
    let codes = storage(&graph.device, "zero BF16 codes", 18 * RANK * 2);
    let other = storage(&graph.device, "zero BF16 successors", 18 * RANK * 2);
    b.state = &other;
    b.dispatch("draft_walk", 1, Some(&codes), [0; 4]);
    let mut encoder = graph.encoder();
    for chat in 0..2 {
        let base = graph.logits + chat * BATCH * VOCAB;
        let mut scores = [0.; 18];
        scores[16 + chat] = 10.;
        // A private nonfinite logit must never reach its neighbor's selector.
        scores[17 - chat] = f32::NAN;
        for i in 0..PROPOSALS {
            graph.write(base + i * capacity(CONTEXT), &scores);
        }
        graph.write(base + PACKED, &vec![0.; PROPOSALS * RANK]);
        graph.write(base + BATCH * VOCAB - 1, &[0.]);
    }
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for op in select {
            op.run(&mut pass, 2 * PROPOSALS, false);
        }
        b.ops[0].run(&mut pass, 2, false);
    }
    let mut profiler = Profiler::new(&graph.device, &graph.queue, false);
    let data = graph.read(
        encoder,
        graph.logits + BATCH * VOCAB - WALK_WORDS - 1,
        BATCH * VOCAB,
        WALK_WORDS,
        2,
        &mut profiler,
    )?;
    for (chat, block) in data.chunks_exact(WALK_WORDS).enumerate() {
        let proposal = unpack(block)?;
        assert_eq!(proposal.ids, [16 + chat as u32; PROPOSALS]);
        assert!(proposal.confidence.iter().all(|&p| p > 0.999));
    }
    Ok(())
}

#[test]
fn rejects_invalid_device_results() {
    let mut data = [0.; WALK_WORDS];
    assert!(unpack(&data).is_ok());
    for bad in [f32::NAN, 1.5, VOCAB as f32, -1.] {
        data[0] = bad;
        assert!(unpack(&data).is_err());
    }
    data[0] = 1.;
    data[1] = f32::NAN;
    assert!(unpack(&data).is_err());
}
