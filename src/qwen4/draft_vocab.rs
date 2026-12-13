//! DFlash 2 can score an ordered subset of the normal Q8_0 output head.
//! The target always scores all tokens. Only committed IDs may extend the
//! shortlist, so rejected guesses never change later proposals.
use super::{
    Engine,
    device::{Builder, DeviceGraph, Dispatch, VOCAB, storage},
    draft::{DraftInput, MIX, PROPOSALS, WIDTH, candidate_plan},
    gguf::{Checkpoint, Q8},
    layer::Head,
};
use anyhow::{Result, ensure};
use wgpu::{Buffer, ComputePass, util::DeviceExt};

const BASE: usize = 24_000;
const COVERAGE_WINDOW: usize = 32;
const MISS_LIMIT: usize = 4;
pub(super) const SHARD: usize = 32_768;
const SHARDS: usize = VOCAB.div_ceil(SHARD);
pub(super) const HEADER: usize = 1 + SHARDS;
pub(super) fn capacity(context: usize) -> usize {
    VOCAB.min(BASE + context)
}
#[cfg(test)]
pub(super) const CAPACITY: usize = BASE + super::CONTEXT;
const _: () = assert!(BASE < VOCAB && PROPOSALS == 7);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DraftVocab {
    #[default]
    Full,
    Reduced,
    Guarded,
}

impl std::str::FromStr for DraftVocab {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "full" => Ok(Self::Full),
            "reduced" => Ok(Self::Reduced),
            "guarded" => Ok(Self::Guarded),
            _ => anyhow::bail!("expected --draft-vocab full|reduced|guarded"),
        }
    }
}

impl Engine {
    /// Prefix and recurrent state belong to the target. The draft token
    /// list is rebuilt from the current conversation on the next request.
    pub fn set_draft_vocab(&mut self, mode: DraftVocab) -> Result<()> {
        ensure!(
            mode == DraftVocab::Full || self.drafter.is_some(),
            "draft vocabulary selection requires DFlash 2"
        );
        self.draft_vocab = mode;
        Ok(())
    }
}

impl DraftVocab {
    /// Start guarded requests with a full block so the opening of a new
    /// format or identifier isn't constrained by the preceding prompt.
    /// Reevaluate on each call, including after an Auto pause. Only count
    /// committed tokens, irrespective of how they were generated.
    pub(super) fn use_shortlist(self, base: &[u32], committed: &[u32], calls: u64) -> bool {
        match self {
            Self::Full => false,
            Self::Reduced => true,
            Self::Guarded => {
                calls > 0
                    && committed
                        .iter()
                        .rev()
                        .take(COVERAGE_WINDOW)
                        .filter(|id| base.binary_search(id).is_err())
                        .take(MISS_LIMIT)
                        .count()
                        < MISS_LIMIT
            }
        }
    }
}

// Vendored from Basalt, with its MIT license in data/basalt/LICENSE.
fn base_ids() -> Result<Vec<u32>> {
    let ids = include_str!("../../data/basalt/qwen4-mtp.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .flat_map(str::split_whitespace)
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        ids.len() == BASE
            && ids.windows(2).all(|pair| pair[0] < pair[1])
            && (ids[BASE - 1] as usize) < VOCAB
            && [248044, 248046]
                .iter()
                .all(|id| ids.binary_search(id).is_ok()),
        "invalid Qwen4 draft vocabulary"
    );
    Ok(ids)
}

pub(super) struct ReducedHead {
    pub(super) base: Vec<u32>,
    map: Buffer,
    project: Vec<Dispatch>,
    paired: [Vec<Dispatch>; 2],
    candidates: Vec<Dispatch>,
}

// Token IDs take 18 bits. The next two bits mark membership in each
// shortlist. Every encoded value is exactly representable as f32.
const MEMBER: u32 = 1 << 18;
const _: () =
    assert!(VOCAB <= MEMBER as usize && VOCAB.is_multiple_of(2) && SHARD.is_multiple_of(2));

fn union_map(mut a: &[u32], mut b: &[u32]) -> (Vec<f32>, [usize; SHARDS]) {
    let mut table = Vec::with_capacity(HEADER + a.len().max(b.len()) + 64);
    table.resize(HEADER, 0.);
    let mut rows = [0; SHARDS];
    while !a.is_empty() || !b.is_empty() {
        let x = a.first().copied().unwrap_or(u32::MAX);
        let y = b.first().copied().unwrap_or(u32::MAX);
        let id = x.min(y);
        let mut entry = id;
        if x == id {
            entry |= MEMBER;
            a = &a[1..];
        }
        if y == id {
            entry |= MEMBER * 2;
            b = &b[1..];
        }
        rows[id as usize / SHARD] += 1;
        table.push(entry as f32);
    }
    table[0] = (table.len() - HEADER) as f32;
    let mut first = 0;
    for (i, n) in rows.iter().enumerate() {
        table[1 + i] = first as f32;
        first += n;
    }
    (table, rows)
}

/// One instance per generation, including when a conversation prefix is
/// reused. The first call always replaces the previous request's GPU map.
#[derive(Default)]
pub(super) struct Shortlist {
    ids: Vec<u32>,
    consumed: usize,
    rows: [usize; SHARDS],
}

impl Shortlist {
    #[cfg(test)]
    pub fn tokens(&self) -> &[u32] {
        &self.ids
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    fn append(&mut self, base: &[u32], committed: &[u32]) -> Result<bool> {
        ensure!(
            committed.len() >= self.consumed,
            "invalid draft conversation length"
        );
        let old = self.ids.len();
        if old == 0 {
            self.ids.reserve(capacity(committed.len()));
            self.ids.extend_from_slice(base);
        }
        // Usually there are just one or two new tokens. Sort larger
        // additions together to avoid many insertions for the first prompt.
        let mut extra = Vec::new();
        for &id in &committed[self.consumed..] {
            ensure!((id as usize) < VOCAB, "draft token outside vocabulary");
            if self.ids.binary_search(&id).is_err() {
                extra.push(id);
            }
        }
        self.consumed = committed.len();
        if extra.len() > 1 {
            extra.sort_unstable();
            extra.dedup();
        }
        if extra.len() > 8 {
            self.ids.extend(extra);
            self.ids.sort_unstable();
        } else {
            for id in extra {
                let at = self.ids.partition_point(|v| *v < id);
                self.ids.insert(at, id);
            }
        }
        Ok(old != self.ids.len())
    }

    fn encode(&mut self) -> Vec<f32> {
        let mut table = Vec::with_capacity(HEADER + self.ids.len());
        table.push(self.ids.len() as f32);
        let mut first = 0;
        for (chunk, rows) in self.rows.iter_mut().enumerate() {
            let end = self
                .ids
                .partition_point(|&id| (id as usize) < (chunk + 1) * SHARD);
            table.push(first as f32);
            *rows = end - first;
            first = end;
        }
        table.extend(self.ids.iter().map(|&id| id as f32));
        table
    }
}

impl ReducedHead {
    pub fn new(graph: &DeviceGraph, weights: &Checkpoint, head: &Head) -> Result<Self> {
        let map = storage(
            &graph.device,
            "DFlash token map",
            (HEADER + capacity(graph.context.tokens)) * 4,
        );
        let mut b = Builder {
            graph,
            checkpoint: weights,
            state: &map,
            prefix: String::new(),
            ops: vec![],
        };
        ensure!(head.shards.len() == SHARDS, "unexpected output head layout");
        for (i, chunk) in head.shards.iter().enumerate() {
            b.dispatch(
                "draft_project",
                SHARD.min(VOCAB - i * SHARD),
                Some(chunk),
                [MIX, i as u32, WIDTH as u32, Q8],
            );
        }
        let project = std::mem::take(&mut b.ops);
        let paired = std::array::from_fn(|compact| {
            for (i, chunk) in head.shards.iter().enumerate() {
                b.dispatch(
                    if compact == 0 {
                        "draft_pair_full"
                    } else {
                        "draft_pair"
                    },
                    SHARD.min(VOCAB - i * SHARD),
                    Some(chunk),
                    [compact as u32, i as u32, 0, 0],
                );
            }
            std::mem::take(&mut b.ops)
        });
        let candidates = candidate_plan(&mut b, true)?;
        Ok(Self {
            base: base_ids()?,
            map,
            project,
            paired,
            candidates,
        })
    }

    pub fn prepare(
        &self,
        graph: &DeviceGraph,
        list: &mut Shortlist,
        committed: &[u32],
    ) -> Result<()> {
        ensure!(
            committed.len() <= graph.context.tokens,
            "draft tokens exceed context"
        );
        // Each turn keeps its own shortlist, but the GPU map is shared.
        if list.append(&self.base, committed)? || graph.pages.is_some() {
            graph
                .queue
                .write_buffer(&self.map, 0, bytemuck::cast_slice(&list.encode()));
        }
        Ok(())
    }

    /// Queue writes would all run before the first head. Place subsequent
    /// maps inside the command stream so each head sees its own token IDs.
    pub fn stage_map(
        &self,
        graph: &DeviceGraph,
        encoder: &mut wgpu::CommandEncoder,
        list: &mut Shortlist,
        committed: &[u32],
    ) -> Result<()> {
        ensure!(
            committed.len() <= graph.context.tokens,
            "draft tokens exceed context"
        );
        list.append(&self.base, committed)?;
        let data = list.encode();
        self.stage(graph, encoder, &data);
        Ok(())
    }

    fn stage(&self, graph: &DeviceGraph, encoder: &mut wgpu::CommandEncoder, data: &[f32]) {
        let src = graph
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("DFlash staged token map"),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        encoder.copy_buffer_to_buffer(&src, 0, &self.map, 0, (data.len() * 4) as u64);
    }

    pub fn prepare_pair(
        &self,
        graph: &DeviceGraph,
        encoder: &mut wgpu::CommandEncoder,
        pair: &mut [DraftInput<'_>],
        first: bool,
    ) -> Result<[usize; SHARDS]> {
        let [a, b] = pair else {
            anyhow::bail!("expected two draft inputs")
        };
        let (left, right) = (
            a.shortlist.as_deref_mut().unwrap(),
            b.shortlist.as_deref_mut().unwrap(),
        );
        left.append(&self.base, a.committed)?;
        right.append(&self.base, b.committed)?;
        let (data, rows) = union_map(&left.ids, &right.ids);
        // Both prompts and their reply budgets fit the shared context.
        ensure!(
            data.len() <= HEADER + capacity(graph.context.tokens),
            "draft union exceeds shared context"
        );
        if first {
            graph
                .queue
                .write_buffer(&self.map, 0, bytemuck::cast_slice(&data));
        } else {
            self.stage(graph, encoder, &data);
        }
        Ok(rows)
    }

    pub fn score_pair(&self, pass: &mut ComputePass<'_>, rows: Option<[usize; SHARDS]>) {
        if let Some(rows) = rows {
            for (op, n) in self.paired[1].iter().zip(rows) {
                op.draft_rows(pass, n);
            }
            for op in &self.candidates {
                op.run(pass, PROPOSALS * 2, false);
            }
        } else {
            for op in &self.paired[0] {
                op.run(pass, 1, false);
            }
        }
    }

    pub fn score(&self, pass: &mut ComputePass<'_>, list: &Shortlist) {
        for (op, rows) in self.project.iter().zip(list.rows) {
            op.draft_rows(pass, rows);
        }
        for op in &self.candidates {
            op.run(pass, PROPOSALS, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::CONTEXT;
    #[test]
    fn paired_map_preserves_private_tokens_and_shard_offsets() {
        let hi = VOCAB as u32 - 1;
        let (table, rows) = union_map(&[1, 2, 32768, hi], &[2, 32767, 65536, hi]);
        assert_eq!(rows, [3, 1, 1, 0, 0, 0, 0, 1]);
        assert_eq!(&table[..HEADER], &[6., 0., 3., 4., 5., 5., 5., 5., 5.]);
        let ids = table[HEADER..]
            .iter()
            .map(|&f| f as u32)
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            [
                1 + MEMBER,
                2 + 3 * MEMBER,
                32767 + 2 * MEMBER,
                32768 + MEMBER,
                65536 + 2 * MEMBER,
                hi + 3 * MEMBER
            ]
        );
    }
    #[test]
    fn cli_and_wire_modes_agree() -> Result<()> {
        assert_eq!(DraftVocab::default(), DraftVocab::Full);
        for name in ["full", "reduced", "guarded"] {
            let mode = name.parse::<DraftVocab>()?;
            assert_eq!(serde_json::to_value(mode)?, name);
            assert_eq!(serde_json::from_value::<DraftVocab>(name.into())?, mode);
        }
        assert!("auto".parse::<DraftVocab>().is_err());
        Ok(())
    }

    #[test]
    fn guarded_window_tracks_only_recent_commits() {
        let base = [1, 2, 3];
        let mode = DraftVocab::Guarded;
        assert!(!mode.use_shortlist(&base, &[1, 2], 0));
        let mut ids = vec![9, 8, 7, 6];
        ids.extend([1; 28]);
        assert!(!mode.use_shortlist(&base, &ids, 1));
        ids.push(3);
        assert!(mode.use_shortlist(&base, &ids, 2));
        assert!(!mode.use_shortlist(&base, &[7; 4], 3));
        assert!(DraftVocab::Reduced.use_shortlist(&base, &[7; 4], 0));
        assert!(!DraftVocab::Full.use_shortlist(&base, &[1; 32], 2));
    }

    #[test]
    fn sorted_unique_committed_ids_and_shards() -> Result<()> {
        let base = base_ids()?;
        let mut list = Shortlist::default();
        let extra = VOCAB as u32 - 1;
        let mut ids = vec![base[0], extra, extra, base[240]];
        assert!(list.append(&base, &ids)?);
        assert_eq!(list.len(), BASE + 1);
        ids.push(extra);
        assert!(!list.append(&base, &ids)?);
        ids.push(extra - 1);
        assert!(list.append(&base, &ids)?);
        let map = list.encode();
        assert_eq!(map.len(), HEADER + BASE + 2);
        assert_eq!(list.rows.iter().sum::<usize>(), BASE + 2);
        for (chunk, &len) in list.rows.iter().enumerate() {
            let start = map[1 + chunk] as usize;
            assert!(
                list.ids[start..start + len]
                    .iter()
                    .all(|&id| id as usize / SHARD == chunk)
            );
        }
        assert!(list.ids.windows(2).all(|v| v[0] < v[1]));
        let mut fresh = Shortlist::default();
        assert!(fresh.append(&base, &[base[0]])?);
        assert_eq!(fresh.ids, base);
        assert!(fresh.append(&base, &[base[0], VOCAB as u32]).is_err());
        assert!(fresh.append(&base, &[]).is_err());
        assert_eq!(capacity(1 << 20), VOCAB);
        let mut maximum = Shortlist::default();
        let missing = (0..VOCAB as u32)
            .filter(|v| base.binary_search(v).is_err())
            .take(CONTEXT)
            .collect::<Vec<_>>();
        maximum.append(&base, &missing)?;
        assert_eq!(maximum.len(), CAPACITY);
        Ok(())
    }
}
