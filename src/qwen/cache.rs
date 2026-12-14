use anyhow::{Result, ensure};

#[cfg(test)]
mod replay;

pub(super) const EXPERTS: usize = 256;
pub(super) const TOP: usize = 8;
pub(super) const MAP_LEN: usize = EXPERTS + super::BATCH * TOP;
pub(super) const PROMPT_MAP_LEN: usize = 2 + 3 * EXPERTS;
pub(super) const GATE_BYTES: usize = 4096 * 84;
pub(super) const EXPERT_BYTES: usize = GATE_BYTES * 2 + 4096 * 144;

pub(super) fn route(logits: &[f32]) -> Result<[(usize, f32); TOP]> {
    ensure!(
        logits.len() == EXPERTS && logits.iter().all(|v| v.is_finite()),
        "invalid expert logits"
    );
    let mut selected = [(usize::MAX, f32::NEG_INFINITY); TOP];
    for (i, &score) in logits.iter().enumerate() {
        let index = selected.partition_point(|&(_, v)| v >= score);
        if index < TOP {
            selected[index..].rotate_right(1);
            selected[index] = (i, score);
        }
    }
    let peak = selected[0].1;
    let mut total = 0.;
    for (_, v) in &mut selected {
        *v = (*v - peak).exp();
        total += *v;
    }
    for (_, v) in &mut selected {
        *v /= total;
    }
    Ok(selected)
}

/// Choice of eviction priority. Both modes use the same number of slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CachePolicy {
    #[default]
    Lru,
    Adaptive,
}

impl std::str::FromStr for CachePolicy {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "lru" => Ok(Self::Lru),
            "adaptive" => Ok(Self::Adaptive),
            _ => anyhow::bail!("expected --cache-policy lru or adaptive"),
        }
    }
}

/// Layer-local resident expert slots. All experts in a wave stay pinned,
/// including hits whose first use is near the end of the wave.
#[cfg_attr(test, derive(Clone, Debug, PartialEq, Eq))]
pub(super) struct Cache {
    pub stride: usize,
    entries: Vec<Option<usize>>,
    permanent: bool,
    used: Vec<u64>,
    clock: u64,
    policy: CachePolicy,
    // Separate from per-request telemetry. An evicted expert keeps its score.
    heat: [u32; EXPERTS],
    prefill: bool,
    pub counts: [u64; EXPERTS],
    pub hits: u64,
    pub misses: u64,
    // Partition shared decode fills by the first row needing each expert.
    pub filled: [bool; EXPERTS],
    pub cpu_experts: u64,
    bypassed: [bool; EXPERTS],
}
impl Cache {
    pub fn new(capacity: usize) -> Self {
        Self {
            stride: EXPERT_BYTES,
            clock: 0,
            policy: CachePolicy::default(),
            heat: [0; EXPERTS],
            prefill: false,
            entries: vec![None; capacity],
            permanent: false,
            used: vec![0; capacity],
            counts: [0; EXPERTS],
            hits: 0,
            misses: 0,
            filled: [false; EXPERTS],
            cpu_experts: 0,
            bypassed: [false; EXPERTS],
        }
    }

    pub fn policy(&self) -> CachePolicy {
        self.policy
    }

    pub fn set_policy(&mut self, policy: CachePolicy) {
        if self.policy != policy {
            self.policy = policy;
            self.heat.fill(0);
        }
    }

    pub fn begin_request(&mut self, reuse: bool) {
        self.hits = 0;
        self.misses = 0;
        self.cpu_experts = 0;
        self.bypassed.fill(false);
        self.counts.fill(0);
        self.prefill = true;
        // A new conversation keeps the physical cache but discounts stale
        // demand. An exact continuation retains its history.
        if !reuse && self.policy == CachePolicy::Adaptive {
            for heat in &mut self.heat {
                *heat >>= 3;
            }
        }
    }

    pub fn begin_decode(&mut self) {
        self.prefill = false;
    }

    pub fn resume_prefill(&mut self) {
        self.prefill = true;
    }

    pub fn decoding(&self) -> bool {
        !self.prefill
    }

    /// Bypass a nonresident expert once per request, only when it has
    /// one assignment in this window. Repeated demand earns a GPU slot.
    /// Keep original indices so CPU results reach the same reduction lanes.
    pub fn split_cold(&mut self, ids: &[usize], waves: &mut Vec<Vec<usize>>) -> Vec<usize> {
        debug_assert!(!self.prefill && ids.len() <= super::BATCH * TOP);
        let mut uses = [0u8; EXPERTS];
        for &id in ids {
            uses[id] += 1;
        }
        let mut cold = Vec::new();
        for wave in waves.iter_mut() {
            wave.retain(|&i| {
                let id = ids[i];
                if uses[id] > 1 || self.bypassed[id] || self.entries.contains(&Some(id)) {
                    return true;
                }
                self.bypassed[id] = true;
                self.counts[id] += 1;
                self.cpu_experts += 1;
                self.misses += 1;
                cold.push(i);
                false
            });
        }
        waves.retain(|wave| !wave.is_empty());
        cold
    }

    /// Consume routes exactly once in token order, never in grouped upload
    /// order. Integer decay has a half-life of about 22 tokens. Even a
    /// continuously selected expert stays below 32 * 65536.
    pub(super) fn observe(&mut self, ids: &[usize]) {
        if self.policy == CachePolicy::Lru {
            return;
        }
        let weight = if self.prefill { 8192 } else { 65536 };
        for row in ids.chunks(TOP) {
            for score in &mut self.heat {
                *score = (*score * 31) >> 5;
            }
            for &id in row {
                self.heat[id] += weight;
            }
        }
    }

    /// Single-token decisions must observe the same old scores as the GPU
    /// map. Account for the new row only after its slots have been checked.
    pub fn finish_row(&mut self, ids: &[usize]) {
        debug_assert_eq!(ids.len(), TOP);
        self.observe(ids);
    }

    /// Empty slots have zero heat and age. Heat ties use the original LRU
    /// order. This is the single ordering for both Rust and the GPU map.
    fn eviction_key(&self, slot: usize) -> (u32, u64, usize) {
        (
            self.entries[slot].map_or(0, |id| self.heat[id]),
            self.used[slot],
            slot,
        )
    }

    /// Return indices into token-major top-k routes. All occurrences of one
    /// expert stay together. Visit current residents before we can evict them,
    /// then leave frequently used weights in the cache for the next batch.
    pub fn schedule(&mut self, ids: &[usize]) -> Vec<Vec<usize>> {
        // Multi-row batches account for demand before assigning slots.
        if ids.len() > TOP {
            self.observe(ids);
        }
        let cap = self.entries.len();
        if ids.len() <= cap {
            return vec![(0..ids.len()).collect()];
        }
        let mut groups: [Vec<usize>; EXPERTS] = std::array::from_fn(|_| Vec::new());
        for (i, &id) in ids.iter().enumerate() {
            groups[id].push(i);
        }
        let mut experts: Vec<_> = (0..EXPERTS).filter(|&e| !groups[e].is_empty()).collect();
        if experts.len() <= cap {
            return vec![(0..ids.len()).collect()];
        }
        let mut cached = [false; EXPERTS];
        for id in self.entries.iter().flatten() {
            cached[*id] = true
        }
        let mut reserve = 0;
        if self.policy == CachePolicy::Adaptive {
            // Process hits first, then upload less popular experts before
            // popular ones. A full wave of misses would evict every hit.
            // Leave room for hot residents, keeping at least half a wave.
            let rank = |e: usize| (self.heat[e], groups[e].len(), *groups[e].last().unwrap());
            experts.sort_unstable_by_key(|&e| rank(e));
            reserve = experts
                .iter()
                .rev()
                .take(cap)
                .filter(|&&e| cached[e])
                .count()
                .min(cap / 2);
            experts.sort_by_key(|&e| !cached[e]);
        } else {
            experts.sort_unstable_by_key(|&e| (!cached[e], groups[e].len(), e));
        }
        let (first, rest) = experts.split_at(cap);
        std::iter::once(first)
            .chain(rest.chunks(cap - reserve))
            .map(|wave| {
                wave.iter()
                    .flat_map(|&id| groups[id].iter().copied())
                    .collect()
            })
            .collect()
    }

    pub fn lookup(
        &mut self,
        ids: &[usize],
        mut upload: impl FnMut(usize, usize),
    ) -> Result<Vec<usize>> {
        let mut pinned = [false; EXPERTS];
        for &id in ids {
            pinned[id] = true
        }
        let mut result = Vec::with_capacity(ids.len());
        for &id in ids {
            self.counts[id] += 1;
            let slot = if self.permanent {
                self.hits += 1;
                id
            } else if let Some(slot) = self.entries.iter().position(|&e| e == Some(id)) {
                self.hits += 1;
                slot
            } else {
                let slot = (0..self.entries.len())
                    .filter(|&i| self.entries[i].is_none_or(|k| !pinned[k]))
                    .min_by_key(|&i| self.eviction_key(i))
                    .ok_or_else(|| anyhow::anyhow!("batch exceeds expert cache"))?;
                upload(id, slot);
                self.filled[id] = true;
                self.entries[slot] = Some(id);
                self.misses += 1;
                slot
            };
            self.clock += 1;
            self.used[slot] = self.clock;
            result.push(slot);
        }
        Ok(result)
    }
    pub fn fits_window(&self, rows: usize) -> bool {
        rows * TOP <= self.entries.len()
    }

    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// Send old ages as ranks. The u64 clock can exceed the exact range of
    /// f32, and only the ordering of (last use, slot) matters for eviction.
    pub fn prompt_map(&self, map: &mut [f32]) {
        debug_assert_eq!(map.len(), PROMPT_MAP_LEN);
        map.fill(-1.);
        map[0] = self.capacity() as f32;
        map[1] = u32::from(self.policy == CachePolicy::Adaptive) as f32;
        for (id, &heat) in self.heat.iter().enumerate() {
            map[2 + EXPERTS + id] = heat as f32;
        }
        let mut ranks: Vec<_> = (0..self.capacity()).collect();
        ranks.sort_unstable_by_key(|&s| (self.used[s], s));
        for (rank, s) in ranks.into_iter().enumerate() {
            map[2 + 2 * EXPERTS + s] = rank as f32;
            if let Some(id) = self.entries[s] {
                map[2 + id] = s as f32;
            }
        }
    }

    /// For K assignments, H distinct resident hits pin at most H of the first
    /// K victims and leave enough slots for the other K-H assignments.
    pub fn routing_map(&self, map: &mut [f32], rows: usize) {
        debug_assert!(map.len() >= EXPERTS + rows * TOP);
        debug_assert!(self.fits_window(rows));
        map.fill(-1.);
        let mut slots: [usize; EXPERTS] = std::array::from_fn(|i| i);
        let slots = &mut slots[..self.entries.len()];
        for (slot, entry) in self.entries.iter().enumerate() {
            if let Some(id) = entry {
                map[*id] = slot as f32;
            }
        }
        // CPU scheduling observes the entire window before lookup. Only
        // pinned hits receive new heat, so all eligible victims simply decay.
        // Reproduce the integer rounding for each row, including new ties.
        let mut keys = [(0, 0, 0); EXPERTS];
        for &slot in slots.iter() {
            let mut key = self.eviction_key(slot);
            if rows > 1 && self.policy == CachePolicy::Adaptive {
                for _ in 0..rows {
                    key.0 = (key.0 * 31) >> 5;
                }
            }
            keys[slot] = key;
        }
        let key = |&i: &usize| keys[i];
        let count = TOP * rows;
        if slots.len() > count {
            slots.select_nth_unstable_by_key(count, key);
        }
        slots[..count].sort_unstable_by_key(key);
        for (dst, &slot) in map[EXPERTS..].iter_mut().zip(&slots[..count]) {
            *dst = slot as f32;
        }
    }

    /// Compact the surviving slots in their original order, evicting by
    /// the normal policy. Report contiguous source runs for device copies.
    pub(super) fn resize(
        &mut self,
        capacity: usize,
        mut copy: impl FnMut(usize, usize, usize),
    ) -> usize {
        assert!(!self.permanent);
        let old = self.capacity();
        let mut discard = [false; EXPERTS];
        if capacity < old {
            let mut victims: Vec<_> = (0..old).collect();
            victims.sort_unstable_by_key(|&i| self.eviction_key(i));
            for &i in &victims[..old - capacity] {
                discard[i] = true;
            }
        }
        let mut evicted = 0;
        let mut dest = 0;
        let mut src = 0;
        while src < old {
            if discard[src] {
                evicted += usize::from(self.entries[src].is_some());
                src += 1;
                continue;
            }
            let start = src;
            while src < old && !discard[src] {
                src += 1;
            }
            if self.entries[start..src].iter().any(Option::is_some) {
                copy(start, dest, src - start);
            }
            self.entries.copy_within(start..src, dest);
            self.used.copy_within(start..src, dest);
            dest += src - start;
        }
        self.entries.resize(capacity, None);
        self.used.resize(capacity, 0);
        evicted
    }

    pub(super) fn mark_resident(&mut self) {
        assert_eq!(self.capacity(), EXPERTS);
        self.permanent = true;
        for (id, slot) in self.entries.iter_mut().enumerate() {
            *slot = Some(id);
        }
    }

    pub(super) fn permanent(&self) -> bool {
        self.permanent
    }

    pub fn invalidate(&mut self) {
        // These immutable slots are never filled or evicted by a request.
        if self.permanent {
            return;
        }
        self.entries.fill(None);
        self.used.fill(0);
        self.heat.fill(0);
    }

    pub fn resident(&self) -> Vec<usize> {
        self.entries.iter().flatten().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_preserves_weights_order_policy_and_history() {
        let mut c = Cache::new(8);
        c.set_policy(CachePolicy::Adaptive);
        c.lookup(&[0, 1, 2, 3, 4, 5, 6, 7], |_, _| {}).unwrap();
        c.lookup(&[0, 2, 4, 6], |_, _| {}).unwrap();
        let mut weights = vec![0, 1, 2, 3, 4, 5, 6, 7];
        for size in [12, 4, 10] {
            let mut next = vec![usize::MAX; size];
            let evicted = c.resize(size, |src, dst, n| {
                next[dst..dst + n].copy_from_slice(&weights[src..src + n])
            });
            assert_eq!(evicted, if size == 4 { 4 } else { 0 });
            for (i, id) in c.entries.iter().enumerate() {
                assert_eq!(next[i], id.unwrap_or(usize::MAX));
            }
            weights = next;
        }
        assert_eq!(c.resident(), [0, 2, 4, 6]);
        assert_eq!(
            (c.hits, c.misses, c.policy()),
            (4, 8, CachePolicy::Adaptive)
        );
        assert_eq!(c.lookup(&[6, 0], |_, _| panic!()).unwrap(), [3, 0]);
    }

    #[test]
    fn bypass_only_first_singletons_and_keep_resident_hits() {
        let mut c = Cache::new(8);
        c.begin_request(false);
        c.lookup(&[0], |_, _| {}).unwrap();
        c.begin_decode();
        let ids = [1, 2, 0, 3, 4, 5, 6, 7, 2, 0, 8, 9, 10, 11, 12, 13];
        let mut waves = c.schedule(&ids);
        let mut cpu = c.split_cold(&ids, &mut waves);
        cpu.sort_unstable();
        assert_eq!(cpu, [0, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15]);
        let gpu = waves
            .into_iter()
            .flatten()
            .map(|i| ids[i])
            .collect::<Vec<_>>();
        assert_eq!(gpu, [0, 0, 2, 2]);
        c.lookup(&gpu, |_, _| {}).unwrap();
        assert_eq!((c.cpu_experts, c.misses, c.hits), (12, 14, 3));
        assert_eq!(c.counts.iter().sum::<u64>(), 17);
        let mut waves = c.schedule(&ids[..TOP]);
        assert!(c.split_cold(&ids[..TOP], &mut waves).is_empty());
        c.begin_request(false);
        c.begin_decode();
        let ids = [20, 21, 22, 23, 24, 25, 26, 27];
        let mut waves = c.schedule(&ids);
        assert_eq!(c.split_cold(&ids, &mut waves).len(), TOP);
        assert!(waves.is_empty());
        assert_eq!(c.cpu_experts, TOP as u64);
    }

    fn step(cache: &mut Cache, ids: [usize; TOP]) {
        cache.lookup(&ids, |_, _| {}).unwrap();
        cache.finish_row(&ids);
    }

    #[test]
    fn hot_experts_survive_one_off_requests_but_eventually_age_out() {
        for policy in [CachePolicy::Lru, CachePolicy::Adaptive] {
            let mut cache = Cache::new(9);
            cache.set_policy(policy);
            let row = |id| [id, 1, 2, 3, 4, 5, 6, 7];
            for _ in 0..20 {
                step(&mut cache, row(0));
            }
            step(&mut cache, row(8));
            step(&mut cache, row(9));
            assert_eq!(
                cache.resident().contains(&0),
                policy == CachePolicy::Adaptive
            );
            for _ in 0..128 {
                step(&mut cache, row(9));
            }
            step(&mut cache, row(10));
            assert!(!cache.resident().contains(&0));
            assert!(cache.resident().contains(&9));
        }
    }

    #[test]
    fn warm_prefill_protects_hot_hits_and_never_reuploads_an_expert() {
        let mut cache = Cache::new(16);
        cache.set_policy(CachePolicy::Adaptive);
        cache
            .lookup(&(0..16).collect::<Vec<_>>(), |_, _| {})
            .unwrap();
        cache.begin_request(false);
        let mut ids: Vec<_> = (0..48).collect();
        for _ in 0..16 {
            ids.extend(0..8);
        }
        let waves = cache.schedule(&ids);
        let mut uploads = vec![];
        let mut visited = vec![];
        for wave in waves {
            let choices: Vec<_> = wave.iter().map(|&i| ids[i]).collect();
            cache.lookup(&choices, |id, _| uploads.push(id)).unwrap();
            visited.extend(wave);
        }
        visited.sort_unstable();
        uploads.sort_unstable();
        assert_eq!(visited, (0..ids.len()).collect::<Vec<_>>());
        assert_eq!(uploads, (16..48).collect::<Vec<_>>());
        assert_eq!(cache.hits + cache.misses, ids.len() as u64);
        assert!((0..8).all(|id| cache.resident().contains(&id)));
        let history = cache.heat;
        cache.begin_request(true);
        assert_eq!(cache.heat, history);
        assert_eq!((cache.hits, cache.misses), (0, 0));
        cache.begin_request(false);
        assert_eq!(cache.heat, history.map(|v| v / 8));
        cache.set_policy(CachePolicy::Lru);
        assert_eq!(cache.heat, [0; EXPERTS]);
        assert_eq!(cache.resident().len(), 16);
    }

    #[test]
    fn candidate_list_matches_pinned_lookup_at_all_cache_sizes() {
        for capacity in [TOP, 9, 15, 16, 17, 32, 64, 128, EXPERTS] {
            let mut cache = Cache::new(capacity);
            cache.set_policy(CachePolicy::Adaptive);
            for t in 0..400 {
                if t == 137 {
                    cache.invalidate();
                }
                // Odd strides give distinct IDs in each row. Mix repeated
                // experts and changing IDs to exercise pinned victims.
                let ids: [usize; TOP] =
                    std::array::from_fn(|i| (t * 11 + i * (1 + 2 * (t % 13))) % EXPERTS);
                let mut map = [0.; MAP_LEN];
                cache.routing_map(&mut map, 1);
                let mut victims = map[EXPERTS..]
                    .iter()
                    .copied()
                    .filter(|slot| *slot >= 0. && !ids.iter().any(|&id| map[id] == *slot));
                let expected = ids.map(|id| {
                    if map[id] >= 0. {
                        map[id] as usize
                    } else {
                        victims.next().unwrap() as usize
                    }
                });
                assert_eq!(cache.lookup(&ids, |_, _| {}).unwrap(), expected);
                cache.finish_row(&ids);
            }
        }
    }

    #[test]
    fn pins_future_hits_and_coalesces_duplicate_uploads() {
        let mut cache = Cache::new(3);
        cache.lookup(&[0, 1, 2], |_, _| {}).unwrap();
        let mut transfers = vec![];
        assert_eq!(
            cache
                .lookup(&[3, 0, 3], |id, _| transfers.push(id))
                .unwrap(),
            [1, 0, 1]
        );
        assert_eq!(transfers, [3]);
        assert_eq!((cache.hits, cache.misses), (2, 4));
    }
    #[test]
    fn large_batch_uploads_each_missing_expert_once() {
        let mut cache = Cache::new(2);
        cache.lookup(&[1, 4], |_, _| {}).unwrap();
        let ids = [1, 3, 3, 2, 5, 4, 4, 3, 2, 1, 6, 5, 6];
        let mut visited = vec![];
        let mut transfers = vec![];
        for wave in cache.schedule(&ids) {
            let selected: Vec<_> = wave.iter().map(|&i| ids[i]).collect();
            let slots = cache.lookup(&selected, |id, _| transfers.push(id)).unwrap();
            for (&id, slot) in selected.iter().zip(slots) {
                assert_eq!(cache.entries[slot], Some(id));
            }
            visited.extend(wave);
        }
        visited.sort_unstable();
        transfers.sort_unstable();
        assert_eq!(visited, (0..ids.len()).collect::<Vec<_>>());
        assert_eq!(transfers, [2, 3, 5, 6]);
    }
    #[test]
    fn top_eight_is_stable_and_normalized() {
        let mut values = [1e4; EXPERTS];
        values[9] += 2.;
        let weights = route(&values).unwrap();
        assert_eq!(weights[0].0, 9);
        assert_eq!(weights[7].0, 6);
        assert!((weights.iter().map(|x| x.1).sum::<f32>() - 1.).abs() < 1e-6);
    }
}
#[test]
fn permanent_cache_survives_invalidation() {
    let mut c = Cache::new(EXPERTS);
    c.mark_resident();
    c.invalidate();
    let ids = [255, 0, 1, 42, 123, 127, 101, 6];
    assert_eq!(
        c.lookup(&ids, |_, _| panic!("permanent expert miss"))
            .unwrap(),
        ids
    );
    assert_eq!((c.hits, c.misses), (8, 0));
}
