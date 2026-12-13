//! A page ID addresses the same 64 positions in every target attention layer.
//! Reservations prevent overcommit, mappings are installed only as rows run.
use super::{AutoRowStats, Engine, TargetRows, context::PAGE, device, target_rows::RowController};
use anyhow::{Result, ensure};
use std::{cmp::Reverse, collections::BinaryHeap};

mod elastic;
pub use elastic::ElasticStats;
mod prefix;
pub use prefix::PrefixStats;
mod migration;
pub use migration::MigrationStats;
pub(super) use migration::SAMPLE_BASE;

#[derive(Clone, Debug, serde::Serialize)]
pub struct PoolStats {
    pub page_tokens: usize,
    pub capacity_pages: usize,
    pub reserved_pages: Vec<usize>,
    pub mapped_pages: Vec<usize>,
    pub backed_pages: usize,
    pub bytes_per_page: usize,
    pub backed_bytes: usize,
    pub gpu_capacity_pages: usize,
    pub gpu_backed_bytes: usize,
    pub host_backed_bytes: usize,
    pub host_mapped_pages: usize,
    pub migration: Option<MigrationStats>,
    pub elastic: Option<ElasticStats>,
    pub prefixes: Option<PrefixStats>,
    pub peak_pages: usize,
    pub reclaimed_pages: u64,
    pub shared_steps: u64,
    pub shared_rows: u64,
    /// DFlash submissions and participating sequences, excluding solo calls.
    pub draft_batches: u64,
    pub batched_drafts: u64,
    pub draft_head_pairs: u64,
    pub draft_readback_bytes: u64,
    pub target_rows: usize,
    pub target_capacity: usize,
    pub adaptive_rows: Option<AutoRowStats>,
    pub wide_steps: u64,
    pub peak_rows: usize,
}

pub(super) struct Pool {
    capacity: usize,
    table: usize,
    migration: Option<migration::Migration>,
    elastic: Option<elastic::Elastic>,
    pub prefixes: Option<PrefixStats>,
    reserved: Vec<usize>,
    pages: Vec<Vec<usize>>,
    // GPU pages have the lowest IDs. Always reuse them before overflow,
    // even after a cancellation frees pages from both tiers.
    free: BinaryHeap<Reverse<usize>>,
    backed: usize,
    peak: usize,
    reclaimed: u64,
    pub next_prefill: usize,
    pub target_rows: usize,
    pub target_capacity: usize,
    pub adaptive_rows: Option<RowController>,
    pub wide_steps: u64,
    pub peak_rows: usize,
    pub shared_steps: u64,
    pub shared_rows: u64,
    pub draft_batches: u64,
    pub batched_drafts: u64,
    pub draft_head_pairs: u64,
    pub draft_readback_bytes: u64,
    pub batch_drafts: bool,
}

impl Pool {
    pub fn new(rows: usize, table: usize, slots: usize, target_capacity: usize) -> Self {
        Self {
            capacity: rows / PAGE,
            table,
            migration: None,
            elastic: None,
            prefixes: None,
            reserved: vec![0; slots],
            pages: vec![Vec::new(); slots],
            free: BinaryHeap::new(),
            backed: 0,
            peak: 0,
            reclaimed: 0,
            next_prefill: 0,
            target_capacity,
            adaptive_rows: None,
            target_rows: device::BATCH,
            wide_steps: 0,
            peak_rows: 0,
            shared_steps: 0,
            shared_rows: 0,
            draft_batches: 0,
            batched_drafts: 0,
            draft_head_pairs: 0,
            draft_readback_bytes: 0,
            batch_drafts: true,
        }
    }

    pub fn mapped_rows(&self, slot: usize) -> usize {
        self.pages[slot].len() * PAGE
    }
    pub fn active_fits(&self, tokens: usize, active: impl Fn(usize) -> bool) -> bool {
        tokens.div_ceil(PAGE)
            + self
                .reserved
                .iter()
                .enumerate()
                .filter(|(i, _)| active(*i))
                .map(|(_, n)| n)
                .sum::<usize>()
            <= self.capacity
    }

    pub fn fits(&self, slot: usize, tokens: usize) -> bool {
        tokens.div_ceil(PAGE) + self.reserved.iter().sum::<usize>() - self.reserved[slot]
            <= self.capacity
    }

    pub fn reserve(&mut self, slot: usize, tokens: usize) {
        assert!(self.fits(slot, tokens));
        self.truncate(slot, tokens);
        self.reserved[slot] = tokens.div_ceil(PAGE);
    }

    pub fn truncate(&mut self, slot: usize, tokens: usize) {
        let keep = tokens.div_ceil(PAGE).min(self.pages[slot].len());
        if let Some(m) = &mut self.migration {
            m.truncate(slot, keep);
        }
        self.reclaimed += (self.pages[slot].len() - keep) as u64;
        self.free
            .extend(self.pages[slot].drain(keep..).map(Reverse));
    }

    fn grow_to(&self, slot: usize, need: usize, gpu_pages: usize) -> Result<usize> {
        ensure!(
            need <= self.reserved[slot],
            "KV page request exceeds reservation"
        );
        let growth = need.saturating_sub(self.pages[slot].len() + self.free.len());
        Ok(if growth == 0 {
            self.backed
        } else {
            let total = self.backed + growth;
            // Don't start host allocation just because GPU capacity isn't
            // a power of two. Grow each tier independently.
            if total <= gpu_pages {
                total.next_power_of_two().min(gpu_pages)
            } else {
                (gpu_pages + (total - gpu_pages).next_power_of_two()).min(self.capacity)
            }
        })
    }

    fn map(&mut self, slot: usize, need: usize, backed: usize) {
        self.free.extend((self.backed..backed).map(Reverse));
        self.backed = backed;
        self.peak = self.peak.max(backed);
        while self.pages[slot].len() < need {
            self.pages[slot].push(self.free.pop().expect("reserved page").0);
        }
    }
}

impl Engine {
    /// Group fresh DFlash blocks in a continuous step. Turning this off
    /// leaves the target scheduler, proposal limits and KV layout unchanged.
    pub fn set_draft_batching(&mut self, enabled: bool) -> Result<()> {
        let Some(pool) = &mut self.graph.pages else {
            anyhow::bail!("draft batching requires continuous mode");
        };
        pool.batch_drafts = enabled;
        Ok(())
    }

    /// Limit the total number of target rows across all ready requests.
    /// The per-request block size and the number of sessions are independent.
    pub fn set_target_rows(&mut self, rows: usize) -> Result<()> {
        self.set_target_policy(TargetRows::Fixed(rows))
    }

    /// Auto starts at eight rows and only probes wider supported windows.
    pub fn set_target_policy(&mut self, policy: TargetRows) -> Result<()> {
        let Some(p) = &mut self.graph.pages else {
            anyhow::bail!("target rows require continuous batching");
        };
        let rows = match policy {
            TargetRows::Fixed(n) => n,
            TargetRows::Auto => device::BATCH,
        };
        ensure!(
            (device::BATCH..=p.target_capacity).contains(&rows),
            "target rows must be between {} and {} on this engine",
            device::BATCH,
            p.target_capacity
        );
        p.target_rows = rows;
        p.adaptive_rows = (policy == TargetRows::Auto).then(RowController::default);
        Ok(())
    }

    pub fn pool_stats(&self) -> Option<PoolStats> {
        let p = self.graph.pages.as_ref()?;
        let bytes = self.graph.kv_cache.attention_bytes_per_token() * PAGE;
        let gpu_pages = self.graph.context.gpu_rows / PAGE;
        Some(PoolStats {
            page_tokens: PAGE,
            capacity_pages: p.capacity,
            reserved_pages: p.reserved.clone(),
            mapped_pages: p.pages.iter().map(Vec::len).collect(),
            backed_pages: p.backed,
            bytes_per_page: bytes,
            backed_bytes: bytes * p.backed,
            gpu_capacity_pages: gpu_pages,
            gpu_backed_bytes: bytes * p.backed.min(gpu_pages),
            host_backed_bytes: bytes * p.backed.saturating_sub(gpu_pages),
            host_mapped_pages: if gpu_pages >= p.backed {
                0
            } else {
                p.pages
                    .iter()
                    .flatten()
                    .filter(|&&id| id >= gpu_pages)
                    .count()
            },
            migration: p.migration.as_ref().map(|m| m.stats),
            elastic: p.elastic.as_ref().map(|e| e.stats),
            prefixes: p.prefixes,
            peak_pages: p.peak,
            reclaimed_pages: p.reclaimed,
            shared_steps: p.shared_steps,
            shared_rows: p.shared_rows,
            draft_batches: p.draft_batches,
            batched_drafts: p.batched_drafts,
            draft_head_pairs: p.draft_head_pairs,
            draft_readback_bytes: p.draft_readback_bytes,
            target_rows: p.target_rows,
            target_capacity: p.target_capacity,
            adaptive_rows: p.adaptive_rows.as_ref().map(|c| c.stats),
            wide_steps: p.wide_steps,
            peak_rows: p.peak_rows,
        })
    }

    /// Portable storage buffers have a fixed size. Grow geometrically and
    /// replace one layer at a time so peak copy space is one layer, not ten.
    pub(super) fn map_rows(&mut self, slot: usize, end: usize) -> Result<()> {
        let p = self.graph.pages.as_ref().expect("paged engine");
        let need = end.div_ceil(PAGE);
        let old = p.pages[slot].len();
        if need <= old {
            return Ok(());
        }
        let gpu_pages = self.graph.context.gpu_rows / PAGE;
        let backed = p.grow_to(slot, need, gpu_pages)?;
        if backed > p.backed {
            let kv = self.graph.kv_cache;
            let gpu_bytes = kv.attention_bytes(backed.min(gpu_pages) * PAGE);
            let host_bytes = kv.attention_bytes(backed.saturating_sub(gpu_pages) * PAGE);
            for layer in self.layers.iter_mut().skip(3).step_by(4) {
                let host = self.graph.host_kv.get(&layer.state);
                let state = grow(&self.graph, Some(&layer.state), gpu_bytes, false)?;
                let tail = grow(&self.graph, host, host_bytes, true)?;
                if state.is_none() && tail.is_none() {
                    continue;
                }
                let old = self.graph.host_kv.remove(&layer.state);
                let state = state.unwrap_or_else(|| layer.state.clone());
                if let Some(host) = tail.or(old) {
                    self.graph.host_kv.insert(state.clone(), host);
                }
                layer.bind_pages(&self.graph, state);
            }
        }
        let p = self.graph.pages.as_mut().unwrap();
        p.map(slot, need, backed);
        let offset = p.table + slot * p.capacity + old;
        let ids = p.pages[slot][old..]
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<_>>();
        self.graph.write(offset, &ids);
        Ok(())
    }

    /// Released pages are immediately reusable. When no sequence owns a
    /// page, also return the underlying GPU buffers to the driver.
    pub(super) fn trim_empty_pool(&mut self) {
        let p = self.graph.pages.as_mut().unwrap();
        if p.reserved.iter().all(|n| *n == 0) {
            p.free.clear();
            p.backed = 0;
            for layer in self.layers.iter_mut().skip(3).step_by(4) {
                self.graph.host_kv.remove(&layer.state);
                layer.bind_pages(
                    &self.graph,
                    device::storage(&self.graph.device, "unmapped attention", 4),
                );
            }
        }
    }
}

/// Install a replacement only after its old contents have been copied.
/// A retry after an allocation failure can skip already-grown layers.
fn grow(
    graph: &device::DeviceGraph,
    old: Option<&wgpu::Buffer>,
    bytes: usize,
    host: bool,
) -> Result<Option<wgpu::Buffer>> {
    if bytes == 0 || old.is_some_and(|b| b.size() >= bytes as u64) {
        return Ok(None);
    }
    let new = device::page_storage(&graph.device, bytes, host)?;
    if let Some(old) = old.filter(|b| b.size() > 4) {
        let mut enc = graph.encoder();
        enc.copy_buffer_to_buffer(old, 0, &new, 0, old.size());
        graph.queue.submit([enc.finish()]);
        graph.device.poll(wgpu::PollType::wait_indefinitely())?;
    }
    Ok(Some(new))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn assign(p: &mut Pool, slot: usize, n: usize) {
        let backed = p.grow_to(slot, n, p.capacity).unwrap();
        p.map(slot, n, backed);
        let mut ids = p
            .pages
            .iter()
            .flatten()
            .chain(p.free.iter().map(|id| &id.0))
            .copied()
            .collect::<Vec<_>>();
        ids.sort_unstable();
        assert_eq!(ids, (0..p.backed).collect::<Vec<_>>());
    }
    #[test]
    fn grow_gpu_before_allocating_the_host_tail() {
        let mut pool = Pool::new(13 * PAGE, 0, 2, device::BATCH);
        pool.reserve(0, 13 * PAGE);
        for (need, expected) in [(1, 1), (3, 4), (5, 5), (6, 6), (7, 7), (8, 9), (11, 13)] {
            let backed = pool.grow_to(0, need, 5).unwrap();
            assert_eq!(backed, expected);
            pool.map(0, need, backed);
        }
        pool.reserve(0, 0);
        pool.reserve(1, 13 * PAGE);
        assert_eq!(pool.grow_to(1, 13, 5).unwrap(), 13);
        pool.map(1, 13, 13);
        assert_eq!(pool.pages[1], (0..13).collect::<Vec<_>>());
    }

    #[test]
    fn active_reservations_include_sparse_high_slots() {
        let mut p = Pool::new(9 * PAGE, 0, 8, device::TARGET_ROWS);
        for i in 0..8 {
            p.reserve(i, PAGE);
            assign(&mut p, i, 1);
        }
        let live = |i| i != 3;
        assert!(!p.active_fits(2 * PAGE + 1, live));
        assert!(p.active_fits(2 * PAGE, live));
        assert!(!p.fits(7, 3 * PAGE));
        p.reserve(3, 0);
        p.reserve(7, 3 * PAGE);
        assign(&mut p, 7, 3);
        assert_eq!(p.backed, 9);
        assert_eq!(p.reclaimed, 1);
    }

    #[test]
    fn interleaved_pages_are_unique_and_recycled() {
        let mut p = Pool::new(5 * PAGE, 0, 2, device::BATCH);
        p.reserve(0, 129);
        p.reserve(1, 127);
        assert_eq!(p.backed, 0);
        assert!(!p.fits(1, 129));
        assign(&mut p, 0, 1);
        assign(&mut p, 1, 1);
        assign(&mut p, 0, 3);
        assert_eq!(p.pages[0], [0, 2, 3]);
        assign(&mut p, 1, 2);
        assert!(p.grow_to(0, 4, p.capacity).is_err());
        p.reserve(0, 64);
        p.reserve(1, 256);
        assign(&mut p, 1, 4);
        assert_eq!(p.pages[0], [0]);
        assert_eq!(p.reclaimed, 2);
        p.reserve(0, 0);
        p.reserve(1, 0);
        assert_eq!(p.free.len(), 5);
    }
}
