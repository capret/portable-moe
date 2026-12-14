//! Sample demand in logical page order. Change physical IDs only between
//! completed target passes, after any rejected verification rows are trimmed.
use super::{Engine, PAGE, Pool, Result, Reverse, device, ensure};
use crate::qwen::{LAYERS, profile::Profiler};
use wgpu::CommandEncoder;

const LAYERS_KV: usize = LAYERS / 4;
const INTERVAL: u64 = 8;
const LIMIT: usize = 2;
const SAMPLES: usize = LAYERS_KV * 32;
pub(in crate::qwen) const SAMPLE_BASE: usize = 48_000 + 512;
const _: () = assert!(SAMPLE_BASE + SAMPLES <= device::PLE);

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct MigrationStats {
    pub rounds: u64,
    pub sparse_rows: u64,
    pub feedback_bytes: u64,
    pub promotions: u64,
    pub demotions: u64,
    /// Payload crossing tiers, excluding the temporary GPU-side copy.
    pub transfer_bytes: u64,
    /// Estimated fraction of selected KV rows served by GPU pages.
    pub last_gpu_fraction: Option<f64>,
}

#[derive(Default, Clone)]
struct Heat {
    score: u32,
    locked_until: u64,
}

struct Anchor {
    slot: usize,
    row: usize,
    count: usize,
}

impl Anchor {
    fn sparse(&self) -> bool {
        self.count / 4 > 512
    }
}

pub(super) struct Migration {
    step: u64,
    anchors: Vec<Anchor>,
    samples: Vec<f32>,
    heat: Vec<Vec<Heat>>,
    pub(super) stats: MigrationStats,
}

impl Migration {
    fn new(slots: usize) -> Self {
        Self {
            step: 0,
            anchors: Vec::with_capacity(slots),
            samples: Vec::new(),
            heat: vec![vec![]; slots],
            stats: Default::default(),
        }
    }

    pub(super) fn truncate(&mut self, slot: usize, keep: usize) {
        self.heat[slot].truncate(keep);
    }

    fn observe(&mut self, pages: &[Vec<usize>], gpu: usize) -> Result<()> {
        let mut local = 0u64;
        let mut total = 0u64;
        let mut samples = self.samples.chunks_exact(SAMPLES);
        // Decay once per sampled step, including retained idle prefixes.
        for (heat, mapped) in self.heat.iter_mut().zip(pages) {
            heat.resize(mapped.len(), Heat::default());
            for h in heat {
                h.score = h.score * 3 / 4;
            }
        }
        for a in &self.anchors {
            let slot = &mut self.heat[a.slot];
            let mut count = |page: usize, weight: usize| {
                slot[page].score += weight as u32;
                total += weight as u64;
                if pages[a.slot][page] < gpu {
                    local += weight as u64;
                }
            };
            if a.sparse() {
                // Each sample represents 16 pools of four positions in one
                // layer. The incomplete final pool always remains visible.
                let ids = samples
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing KV sample row"))?;
                for &id in ids {
                    ensure!(
                        id >= 0. && id.fract() == 0. && id < (a.count / 4).div_ceil(16) as f32,
                        "invalid sampled KV page {id}"
                    );
                    count(id as usize, 64);
                }
                if !a.count.is_multiple_of(4) {
                    count((a.count - 1) / PAGE, (a.count % 4) * LAYERS_KV);
                }
            } else {
                // Dense attention visits every earlier position equally.
                for i in 0..a.count.div_ceil(PAGE) {
                    count(i, (a.count - i * PAGE).min(PAGE) * LAYERS_KV);
                }
            }
        }
        self.stats.rounds += 1;
        self.stats.last_gpu_fraction = (total > 0).then(|| local as f64 / total as f64);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Page {
    slot: usize,
    index: usize,
    id: usize,
}

#[derive(Clone, Copy)]
struct Move {
    from: Page,
    dest: usize,
    victim: Option<Page>,
}

impl Pool {
    pub(in crate::qwen) fn reset_samples(&mut self) {
        if let Some(m) = &mut self.migration {
            m.anchors.clear();
            m.samples.clear();
        }
    }

    pub(in crate::qwen) fn sample_decode(
        &mut self,
        gpu: usize,
        rows: impl Iterator<Item = (usize, usize, usize)>,
    ) {
        let Some(m) = &mut self.migration else { return };
        if self.backed <= gpu {
            return;
        }
        let sample = m.step.is_multiple_of(INTERVAL);
        m.step += 1;
        if sample {
            m.anchors
                .extend(rows.map(|(slot, row, count)| Anchor { slot, row, count }));
        }
    }

    pub(in crate::qwen) fn sample_phase(&self, slot: usize) -> usize {
        let Some(m) = &self.migration else { return 0 };
        if m.anchors.iter().any(|a| a.slot == slot && a.sparse()) {
            1 + (m.stats.rounds as usize % 16)
        } else {
            0
        }
    }

    // Require at least 50% more demand before displacing a live page.
    // An idle cursor can yield space immediately. Cool down both pages
    // to suppress oscillation around the threshold.
    fn next_move(&mut self, gpu: usize, active: u8) -> Option<Move> {
        let m = self.migration.as_mut()?;
        let mut hot = None;
        let mut cold = None;
        let mut high = 0;
        let mut low = u32::MAX;
        for a in &m.anchors {
            if active & (1 << a.slot) == 0 {
                continue;
            }
            for (index, &id) in self.pages[a.slot].iter().enumerate() {
                let h = &m.heat[a.slot][index];
                if id >= gpu && h.score > high && h.locked_until <= m.stats.rounds {
                    hot = Some(Page {
                        slot: a.slot,
                        index,
                        id,
                    });
                    high = h.score;
                }
            }
        }
        let from = hot?;
        let free = self.free.peek().is_some_and(|id| id.0 < gpu);
        if !free {
            for (slot, pages) in self.pages.iter().enumerate() {
                let live = active & (1 << slot) != 0;
                // Protect prefill chunks until they enter decode.
                if live && !m.anchors.iter().any(|a| a.slot == slot) {
                    continue;
                }
                for (index, &id) in pages.iter().enumerate() {
                    let h = &m.heat[slot][index];
                    if id >= gpu || (live && h.locked_until > m.stats.rounds) {
                        continue;
                    }
                    let score = if live { h.score } else { 0 };
                    if score < low {
                        low = score;
                        cold = Some(Page { slot, index, id });
                    }
                }
            }
            if cold.is_none() || high <= low + low / 2 + 64 {
                return None;
            }
        }
        let dest = if let Some(v) = cold {
            self.pages[v.slot][v.index] = from.id;
            m.heat[v.slot][v.index].locked_until = m.stats.rounds + 3;
            m.stats.demotions += 1;
            v.id
        } else {
            let id = self.free.pop().unwrap().0;
            self.free.push(Reverse(from.id));
            id
        };
        self.pages[from.slot][from.index] = dest;
        m.heat[from.slot][from.index].locked_until = m.stats.rounds + 3;
        m.stats.promotions += 1;
        Some(Move {
            from,
            dest,
            victim: cold,
        })
    }
}

impl device::DeviceGraph {
    /// Append just the sparse anchors to the ordinary target result mapping.
    /// No extra queue submission, fence or map for frequency tracking.
    pub(in crate::qwen) fn read_target(
        &mut self,
        mut encoder: CommandEncoder,
        words: usize,
        profiler: &mut Profiler,
    ) -> Result<Vec<f32>> {
        let Some(m) = self.pages.as_ref().and_then(|p| p.migration.as_ref()) else {
            return self.read(encoder, device::RESULT, 1, words, 1, profiler);
        };
        self.stage_read(&mut encoder, device::RESULT, 0, words);
        let mut end = words;
        for a in m.anchors.iter().filter(|a| a.sparse()) {
            self.stage_read(
                &mut encoder,
                a.row * device::STRIDE + SAMPLE_BASE,
                end,
                SAMPLES,
            );
            end += SAMPLES;
        }
        let mut data = self.finish_read(encoder, end * 4, profiler)?;
        if end > words {
            let m = self.pages.as_mut().unwrap().migration.as_mut().unwrap();
            m.samples.extend_from_slice(&data[words..]);
            m.stats.sparse_rows += ((end - words) / SAMPLES) as u64;
            m.stats.feedback_bytes += ((end - words) * 4) as u64;
            data.truncate(words);
        }
        Ok(data)
    }
}

impl Engine {
    /// Enable frequency-guided movement in a host-backed continuous pool.
    pub fn set_kv_migration(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.model().supports_kv_migration(),
            "frequency-guided migration requires sparse attention"
        );
        let p = self
            .graph
            .pages
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("KV migration requires continuous mode"))?;
        ensure!(
            !enabled || self.graph.context.host_attention_bytes != 0,
            "KV migration needs host KV pages"
        );
        ensure!(
            self.turns.iter().all(Option::is_none),
            "change KV migration between requests"
        );
        p.migration = enabled.then(|| Migration::new(p.pages.len()));
        Ok(())
    }

    pub(in crate::qwen) fn migrate_kv(&mut self, active: u8) -> Result<()> {
        let gpu = self.graph.context.gpu_rows / PAGE;
        let pool = self.graph.pages.as_mut().unwrap();
        let Some(m) = &mut pool.migration else {
            return Ok(());
        };
        if m.anchors.is_empty() {
            return Ok(());
        }
        m.observe(&pool.pages, gpu)?;
        let mut moves = Vec::new();
        for _ in 0..LIMIT {
            let Some(action) = pool.next_move(gpu, active) else {
                break;
            };
            moves.push(action);
        }
        if moves.is_empty() {
            return Ok(());
        }
        let bytes = self.graph.kv_cache.attention_bytes(PAGE) as u64;
        let table = pool.table;
        let capacity = pool.capacity;
        let m = pool.migration.as_mut().unwrap();
        m.stats.transfer_bytes =
            (m.stats.promotions + m.stats.demotions) * bytes * LAYERS_KV as u64;

        // The head readback is finished. Reuse its now-dead logits for
        // one layer-page instead of allocating another resident buffer.
        let scratch = (self.graph.logits * 4) as u64;
        debug_assert!(scratch + bytes <= self.graph.scratch.size());
        let mut encoder = self.graph.encoder();
        for layer in self.layers.iter().skip(3).step_by(4) {
            let local = &layer.state;
            let host = &self.graph.host_kv[local];
            for op in &moves {
                let src = (op.from.id - gpu) as u64 * bytes;
                let dst = op.dest as u64 * bytes;
                if op.victim.is_some() {
                    encoder.copy_buffer_to_buffer(local, dst, &self.graph.scratch, scratch, bytes);
                }
                encoder.copy_buffer_to_buffer(host, src, local, dst, bytes);
                if op.victim.is_some() {
                    encoder.copy_buffer_to_buffer(&self.graph.scratch, scratch, host, src, bytes);
                }
            }
        }
        self.graph.queue.submit([encoder.finish()]);
        // These writes are ordered after the copies and before the next
        // compute submission. No shader can observe a half-migrated page.
        let remap = |page: Page, id: usize| {
            self.graph
                .write(table + page.slot * capacity + page.index, &[id as f32]);
        };
        for op in moves {
            remap(op.from, op.dest);
            if let Some(v) = op.victim {
                remap(v, op.from.id);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Pool {
        let mut p = Pool::new(4 * PAGE, 0, 2, 8);
        p.migration = Some(Migration::new(2));
        for slot in 0..2 {
            p.reserve(slot, 2 * PAGE);
            p.map(slot, 2, 4);
        }
        p
    }

    fn sample(p: &mut Pool, active: u8) {
        p.reset_samples();
        let m = p.migration.as_mut().unwrap();
        m.step = 0;
        p.sample_decode(
            2,
            (0..2)
                .filter(|&s| active & (1 << s) != 0)
                .map(|s| (s, s, PAGE * 2)),
        );
        p.migration.as_mut().unwrap().observe(&p.pages, 2).unwrap();
    }

    #[test]
    fn idle_prefix_yields_pages_and_can_return_after_cancellation() {
        let mut p = fixture();
        sample(&mut p, 2);
        assert!(p.next_move(2, 3).is_none(), "protect prefill");
        assert_eq!(p.next_move(2, 2).unwrap().victim.unwrap().slot, 0);
        assert!(p.next_move(2, 2).unwrap().victim.is_some());
        assert!(p.next_move(2, 2).is_none());
        assert_eq!(p.pages, [vec![2, 3], vec![0, 1]]);
        p.reserve(1, 0);
        assert!(p.migration.as_ref().unwrap().heat[1].is_empty());
        sample(&mut p, 1);
        assert!(p.next_move(2, 1).is_none(), "cooldown");
        sample(&mut p, 1);
        sample(&mut p, 1);
        assert!(p.next_move(2, 1).unwrap().victim.is_none());
        assert!(p.next_move(2, 1).unwrap().victim.is_none());
        assert_eq!(p.pages[0], [0, 1]);
        assert_eq!(p.free.peek(), Some(&Reverse(2)));
    }

    #[test]
    fn dense_ties_and_no_overflow_do_not_copy() {
        let mut p = fixture();
        p.sample_decode(4, [(0, 0, 64)].into_iter());
        assert!(p.migration.as_ref().unwrap().anchors.is_empty());
        sample(&mut p, 3);
        assert!(p.next_move(2, 3).is_none());
        assert_eq!(
            p.migration.as_ref().unwrap().stats.last_gpu_fraction,
            Some(0.5)
        );
    }

    #[test]
    fn sparse_selection_promotes_hot_pages_within_one_chat() {
        let mut p = Pool::new(64 * PAGE, 0, 1, 8);
        p.reserve(0, 64 * PAGE);
        p.map(0, 64, 64);
        p.migration = Some(Migration::new(1));
        p.sample_decode(32, [(0, 0, 4096)].into_iter());
        let m = p.migration.as_mut().unwrap();
        m.samples = (0..SAMPLES).map(|i| (32 + i % 32) as f32).collect();
        m.observe(&p.pages, 32).unwrap();
        assert_eq!(m.stats.last_gpu_fraction, Some(0.));
        let op = p.next_move(32, 1).unwrap();
        assert_eq!((op.from.id, op.dest), (32, 0));
        assert_eq!((p.pages[0][32], p.pages[0][0]), (0, 32));
        let next = p.next_move(32, 1).unwrap();
        assert_eq!((next.from.id, next.dest), (33, 1));
    }
}
