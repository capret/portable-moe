//! One replay owns a shared compressed buffer, resized when the ratio changes.
//! The local ring and attention sinks remain private.
//! All indices are relative to the compressed rows, independent of window length.
use super::{
    MAX_REPLAY,
    compression::{PACKED_BYTES, TOPK},
    device::Device,
};
use crate::gpu::buffer::try_storage;
use anyhow::{Result, ensure};
use serde::Serialize;
use std::ops::Range;

pub const CANDIDATE_SOURCE: usize = 20;

pub fn ratio(source: usize) -> usize {
    if source == CANDIDATE_SOURCE { 1 } else { 2 }
}

pub fn source_for(layer: usize) -> Result<Option<usize>> {
    match layer {
        0..=1 => Ok(None),
        2..=7 => Ok(Some(2)),
        8..=13 => Ok(Some(8)),
        14..=19 => Ok(Some(14)),
        CANDIDATE_SOURCE..super::BLOCKS => Ok(Some(CANDIDATE_SOURCE)),
        _ => anyhow::bail!("unsupported DeepSeek layer {layer}"),
    }
}

// The last KV owner projects all keys once. Every fourth block has its
// own query weights and publishes a new selection for the next group.
pub fn index_for(layer: usize) -> Result<Option<usize>> {
    Ok(match source_for(layer)? {
        Some(CANDIDATE_SOURCE) => Some(layer - (layer - CANDIDATE_SOURCE) % 4),
        owner => owner,
    })
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Report {
    pub source_layer: usize,
    pub index_source_layer: usize,
    pub kv_rows: usize,
    pub index_entries: usize,
    pub uploaded_bytes: usize,
}

// Store the rows first, then one tightly packed, replaceable selection
// per query. Only complete compression groups are visible.
struct Layout {
    ratio: usize,
    rows: usize,
    indices: Vec<Range<u32>>,
    bytes: usize,
}

impl Layout {
    fn new(tokens: usize, ratio: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_REPLAY).contains(&tokens),
            "invalid shared cache length"
        );
        let rows = tokens / ratio;
        let mut end = u32::try_from(rows * PACKED_BYTES / 4)?;
        let indices = (1..=tokens)
            .map(|length| {
                let start = end;
                end += (length / ratio).min(TOPK) as u32;
                start..end
            })
            .collect();
        Ok(Self {
            ratio,
            rows,
            indices,
            bytes: end as usize * 4,
        })
    }

    fn validate(&self, pos: usize, has_row: bool, ids: &[u32]) -> Result<()> {
        ensure!(
            pos < self.indices.len() && has_row == (pos + 1).is_multiple_of(self.ratio),
            "unexpected group completion at position {pos}"
        );
        ensure!(
            ids.len() == self.indices[pos].len()
                && ids.windows(2).all(|pair| pair[0] < pair[1])
                && ids
                    .last()
                    .is_none_or(|&id| (id as usize) < (pos + 1) / self.ratio),
            "invalid shared selection at position {pos}"
        );
        Ok(())
    }
}

pub struct Selection<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub offset_words: u32,
    pub count: u32,
}

struct Retained {
    keys: wgpu::Buffer,
    candidates: Vec<Vec<u32>>,
}

pub struct Cache {
    source: usize,
    index_source: usize,
    retained: Option<Retained>,
    storage: wgpu::Buffer,
    layout: Layout,
    published: usize,
    uploaded: usize,
}

impl Cache {
    pub fn new(dev: &Device, tokens: usize, source: usize) -> Result<Self> {
        ensure!(source_for(source)? == Some(source), "invalid shared source");
        let layout = Layout::new(tokens, ratio(source))?;
        let storage = try_storage(
            &dev.gpu.raw_device,
            "DeepSeek shared compressed KV and indices",
            layout.bytes.max(4),
        )?;
        Ok(Self {
            source,
            index_source: source,
            retained: None,
            storage,
            layout,
            published: 0,
            uploaded: 0,
        })
    }

    // The new source overwrites the same ranges in queue order. Reset
    // visibility first: every valid ID must refer to a newly written row.
    pub fn restart(&mut self, dev: &Device, source: usize, tokens: usize) -> Result<()> {
        ensure!(
            source > self.source
                && source_for(source)? == Some(source)
                && tokens == self.layout.indices.len()
                && self.published == tokens,
            "invalid shared cache handoff to block {source}"
        );
        if ratio(source) != self.layout.ratio {
            *self = Self::new(dev, tokens, source)?;
            return Ok(());
        }
        self.source = source;
        self.index_source = source;
        self.published = 0;
        self.uploaded = 0;
        Ok(())
    }

    pub fn retain_index(&mut self, keys: wgpu::Buffer, candidates: &[Vec<u32>]) -> Result<()> {
        ensure!(
            self.source == CANDIDATE_SOURCE
                && self.index_source == self.source
                && self.published == self.layout.rows
                && self.retained.is_none()
                && candidates.len() == self.published,
            "incomplete candidate source"
        );
        self.retained = Some(Retained {
            keys,
            candidates: candidates.to_vec(),
        });
        Ok(())
    }

    // Reuse the key and KV buffers. Hide the old index ranges until each
    // query has run the new indexer, even when the entire prefix fits.
    pub fn begin_refresh(&mut self, layer: usize, tokens: usize) -> Result<()> {
        ensure!(
            self.retained.is_some()
                && layer > self.index_source
                && source_for(layer)? == Some(self.source)
                && index_for(layer)? == Some(layer)
                && self.published == tokens
                && self.layout.rows == tokens,
            "invalid index refresh at block {layer}"
        );
        self.index_source = layer;
        self.published = 0;
        self.uploaded = 0;
        Ok(())
    }

    pub fn refresh_inputs(&self, pos: usize) -> Result<(&wgpu::Buffer, &[u32])> {
        ensure!(
            self.index_source != self.source && pos == self.published && pos < self.layout.rows,
            "invalid refresh position {pos}"
        );
        let state = self
            .retained
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing index keys"))?;
        Ok((&state.keys, &state.candidates[pos]))
    }

    pub fn for_consumer(&self, index_source: usize, tokens: usize) -> Result<&Self> {
        ensure!(
            self.index_source == index_source
                && self.published == tokens
                && self.layout.indices.len() == tokens,
            "missing completed selection from block {index_source}"
        );
        Ok(self)
    }

    // Queue writes precede the attention dispatch for this token.
    pub fn publish(
        &mut self,
        dev: &Device,
        pos: usize,
        row: Option<&[u8; PACKED_BYTES]>,
        ids: &[u32],
    ) -> Result<()> {
        ensure!(
            pos == self.published,
            "out-of-order compressed position {pos}"
        );
        let refresh = self.index_source != self.source;
        ensure!(
            !refresh || row.is_none(),
            "an index refresh cannot modify KV"
        );
        self.layout.validate(pos, row.is_some() || refresh, ids)?;
        if let Some(row) = row {
            dev.gpu.queue.write_buffer(
                &self.storage,
                (pos / self.layout.ratio * PACKED_BYTES) as u64,
                row,
            );
            self.uploaded += PACKED_BYTES;
        }
        // Up to TOPK the only valid sorted selection is the full prefix.
        // For later queries replace just the list, never the KV rows.
        if !ids.is_empty() && (!refresh || pos >= TOPK) {
            let offset = u64::from(self.layout.indices[pos].start) * 4;
            let data = bytemuck::cast_slice(ids);
            dev.gpu.queue.write_buffer(&self.storage, offset, data);
            self.uploaded += data.len();
        }
        self.published += 1;
        Ok(())
    }

    pub fn selection(&self, pos: usize) -> Result<Selection<'_>> {
        ensure!(
            pos < self.published,
            "unpublished compressed position {pos}"
        );
        let range = &self.layout.indices[pos];
        Ok(Selection {
            buffer: &self.storage,
            offset_words: range.start,
            count: range.end - range.start,
        })
    }

    pub fn uploaded_bytes(&self) -> usize {
        self.uploaded
    }

    pub fn report(&self, before: usize) -> Result<Report> {
        let expected = if self.source == self.index_source {
            self.layout.bytes
        } else {
            self.layout.rows.saturating_sub(TOPK) * TOPK * 4
        };
        ensure!(
            self.published == self.layout.indices.len() && self.uploaded == expected,
            "incomplete compressed cache"
        );
        Ok(Report {
            source_layer: self.source,
            index_source_layer: self.index_source,
            kv_rows: self.layout.rows,
            index_entries: (self.layout.bytes - self.layout.rows * PACKED_BYTES) / 4,
            uploaded_bytes: self
                .uploaded
                .checked_sub(before)
                .ok_or_else(|| anyhow::anyhow!("compressed upload counter went backwards"))?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_schedule_includes_ratio_one_consumers() -> Result<()> {
        for (i, owner) in [None, None]
            .into_iter()
            .chain([Some(2); 6])
            .chain([Some(8); 6])
            .chain([Some(14); 6])
            .chain([Some(20); 20])
            .enumerate()
        {
            assert_eq!(source_for(i)?, owner);
        }
        for (start, stop) in [
            (2, 8),
            (8, 14),
            (14, 20),
            (20, 24),
            (24, 28),
            (28, 32),
            (32, 36),
            (36, 40),
        ] {
            for layer in start..stop {
                assert_eq!(index_for(layer)?, Some(start));
            }
        }
        assert!(source_for(super::super::BLOCKS).is_err());
        Ok(())
    }

    #[test]
    fn every_token_publishes_a_ratio_one_row() -> Result<()> {
        let layout = Layout::new(4, 1)?;
        assert_eq!(layout.bytes, 1192);
        assert_eq!(layout.indices, [288..289, 289..291, 291..294, 294..298]);
        layout.validate(0, true, &[0])?;
        assert!(layout.validate(0, false, &[0]).is_err());
        assert!(layout.validate(1, true, &[0, 2]).is_err());
        layout.validate(3, true, &[0, 1, 2, 3])?;
        assert_eq!(
            Layout::new(MAX_REPLAY, 1)?.indices.last().unwrap().len(),
            TOPK
        );
        Ok(())
    }

    #[test]
    fn index_spans_include_only_completed_pairs() -> Result<()> {
        assert_eq!(Layout::new(1, 2)?.bytes, 0);
        let layout = Layout::new(4, 2)?;
        assert_eq!(layout.bytes, 592);
        assert_eq!(layout.indices, [144..144, 144..145, 145..146, 146..148]);
        assert!(layout.validate(0, false, &[0]).is_err());
        assert!(layout.validate(1, false, &[0]).is_err());
        assert!(layout.validate(2, false, &[1]).is_err());
        assert!(layout.validate(3, true, &[0, 0]).is_err());
        assert!(layout.validate(3, true, &[1, 0]).is_err());
        layout.validate(3, true, &[0, 1])?;
        let full = Layout::new(MAX_REPLAY, 2)?;
        assert_eq!(full.indices.last().unwrap().len(), TOPK);
        assert!(Layout::new(MAX_REPLAY + 1, 2).is_err());
        Ok(())
    }
}
