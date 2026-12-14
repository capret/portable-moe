//! Device state for a single compressed KV owner. Consumers borrow the
//! same packed rows and current selection. A refresh replaces IDs only.
use super::super::{
    MAX_REPLAY,
    compression::{INDEX_HEAD, PACKED_BYTES, TOPK},
    device::Device,
    shared::{self, Selection},
};
use crate::gpu::buffer::try_storage;
use anyhow::{Result, ensure};

pub(super) struct History {
    kv: wgpu::Buffer,
    keys: wgpu::Buffer,
    capacity: usize,
    pub(super) len: usize,
    selected: u32,
}

impl History {
    pub(super) fn new(dev: &Device, layer: usize) -> Result<Self> {
        ensure!(shared::source_for(layer)? == Some(layer), "not a KV owner");
        let capacity = MAX_REPLAY / shared::ratio(layer);
        let gpu = &dev.gpu.raw_device;
        Ok(Self {
            kv: try_storage(
                gpu,
                "decode KV and selection",
                capacity * PACKED_BYTES + TOPK * 4,
            )?,
            keys: try_storage(gpu, "decode index keys", capacity * INDEX_HEAD * 4)?,
            capacity,
            len: 0,
            selected: 0,
        })
    }

    pub(super) fn push(
        &mut self,
        dev: &Device,
        packed: &[u8; PACKED_BYTES],
        key: &[f32],
    ) -> Result<()> {
        ensure!(
            self.len < self.capacity && key.len() == INDEX_HEAD,
            "invalid compressed append"
        );
        let queue = &dev.gpu.queue;
        queue.write_buffer(&self.kv, (self.len * PACKED_BYTES) as u64, packed);
        queue.write_buffer(
            &self.keys,
            (self.len * INDEX_HEAD * 4) as u64,
            bytemuck::cast_slice(key),
        );
        self.len += 1;
        Ok(())
    }

    pub(super) fn scores(
        &self,
        dev: &Device,
        mut q: Vec<f32>,
        weights: &[f32],
    ) -> Result<Vec<f32>> {
        q.extend(weights.iter().map(|&v| super::math::bf(v) / 64.));
        dev.index_scores(&q, &self.keys, self.len)
    }

    pub(super) fn publish(&mut self, dev: &Device, ids: &[u32]) -> Result<()> {
        validate_selection(self.len, ids)?;
        if !ids.is_empty() {
            dev.gpu.queue.write_buffer(
                &self.kv,
                (self.capacity * PACKED_BYTES) as u64,
                bytemuck::cast_slice(ids),
            );
        }
        self.selected = ids.len() as u32;
        Ok(())
    }

    pub(super) fn selection(&self) -> Selection<'_> {
        Selection {
            buffer: &self.kv,
            offset_words: (self.capacity * PACKED_BYTES / 4) as u32,
            count: self.selected,
        }
    }
}

fn validate_selection(len: usize, ids: &[u32]) -> Result<()> {
    ensure!(
        ids.len() == len.min(TOPK)
            && ids.windows(2).all(|v| v[0] < v[1])
            && ids.last().is_none_or(|&v| (v as usize) < len),
        "invalid incremental index selection"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_references_only_visible_rows() {
        assert!(validate_selection(0, &[]).is_ok());
        assert!(validate_selection(2, &[0, 1]).is_ok());
        assert!(validate_selection(2, &[0, 2]).is_err());
        assert!(validate_selection(2, &[1, 1]).is_err());
        assert!(validate_selection(2, &[1, 0]).is_err());
        assert!(validate_selection(2, &[0]).is_err());
        let ids: Vec<u32> = (1..=TOPK as u32).collect();
        assert!(validate_selection(TOPK + 1, &ids).is_ok());
        assert!(validate_selection(TOPK, &ids).is_err());
    }
}
