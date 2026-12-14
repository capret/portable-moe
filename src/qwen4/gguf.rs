use anyhow::{Context, Result, bail, ensure};
use half::f16;
use memmap2::Mmap;
use std::{collections::HashMap, fs::File, path::Path};

pub(super) const F32: u32 = 0;
pub(super) const Q8: u32 = 8;
pub(super) const Q2K: u32 = 10;
pub(super) const Q4K: u32 = 12;
pub(super) const IQ4NL: u32 = 20;
pub(super) const BF16: u32 = 30;

pub(super) struct Tensor {
    file: usize,
    offset: usize,
    bytes: usize,
    dims: Vec<usize>,
    kind: u32,
}

#[derive(Default)]
pub(super) struct Checkpoint {
    maps: Vec<Mmap>,
    files: Vec<File>,
    tensors: HashMap<String, Tensor>,
    pub vocab: Vec<String>,
    pub merges: Vec<String>,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub sizes: Vec<u64>,
    pub context_length: usize,
    indexer: [u32; 3],
    pool_ratios: Vec<u32>,
}

struct Header<'a>(&'a [u8]);

impl<'a> Header<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (data, remaining) = self
            .0
            .split_at_checked(n)
            .context("truncated GGUF header")?;
        self.0 = remaining;
        Ok(data)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<&'a str> {
        let len = usize::try_from(self.u64()?)?;
        Ok(std::str::from_utf8(self.take(len)?)?)
    }
    fn field(&mut self, name: &str, model: &mut Checkpoint) -> Result<()> {
        let mut ty = self.u32()?;
        let mut len = 1;
        if ty == 9 {
            ty = self.u32()?;
            len = usize::try_from(self.u64()?)?;
        }
        ensure!(len <= 1_000_000, "unexpected array in {name}");
        match ty {
            4 if name == "qwen4exp.context_length" && len == 1 => {
                let n = self.u32()? as usize;
                ensure!(
                    n > 0 && (model.context_length == 0 || model.context_length == n),
                    "invalid or conflicting Qwen4 context length"
                );
                model.context_length = n;
            }
            4 if name.starts_with("qwen4exp.attention.indexer.") && len == 1 => {
                let value = self.u32()?;
                match name {
                    "qwen4exp.attention.indexer.head_count" => model.indexer[0] = value,
                    "qwen4exp.attention.indexer.key_length" => model.indexer[1] = value,
                    "qwen4exp.attention.indexer.top_k" => model.indexer[2] = value,
                    _ => {}
                }
            }
            5 if name == "qwen4exp.attention.compress_ratios" => {
                for _ in 0..len {
                    model.pool_ratios.push(self.u32()?);
                }
            }
            8 => {
                for _ in 0..len {
                    let v = self.string()?;
                    match name {
                        "general.architecture" => ensure!(v == "qwen4exp", "expected qwen4exp"),
                        "tokenizer.ggml.pre" => ensure!(v == "qwen4", "unexpected tokenizer"),
                        "tokenizer.ggml.tokens" => model.vocab.push(v.to_owned()),
                        "tokenizer.ggml.merges" => model.merges.push(v.to_owned()),
                        _ => {}
                    }
                }
            }
            10 => {
                for _ in 0..len {
                    let v = self.u64()?;
                    match name {
                        "qwen4exp.ple.layer_multipliers" => model.multipliers.push(v),
                        "qwen4exp.ple.head_offsets" => model.offsets.push(v),
                        "qwen4exp.ple.head_vocab_sizes" => model.sizes.push(v),
                        _ => {}
                    }
                }
            }
            _ => {
                let width = match ty {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    11 | 12 => 8,
                    _ => bail!("unsupported GGUF metadata type {ty}"),
                };
                self.take(width * len)?;
            }
        }
        Ok(())
    }
}

impl Checkpoint {
    // Embeddings are gathered on the host. Routed experts have their own
    // budget. The remaining weights include the sharded output projection.
    pub fn dense_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .filter(|(name, _)| {
                !name.ends_with("token_embd.weight") && !name.ends_with("_exps.weight")
            })
            .map(|(_, tensor)| tensor.bytes as u64)
            .sum()
    }

    pub fn open(dir: &Path) -> Result<Self> {
        let mut model = Self::default();
        for part in 1..=3 {
            let path = dir.join(format!("Qwen4-35B-A3B-Q2_K-{part:05}-of-00003.gguf"));
            let file = File::open(&path).with_context(|| path.display().to_string())?;
            // SAFETY: the published, immutable checkpoint shards are opened read-only.
            // They must not be rewritten while an engine holds the mapping.
            let map = unsafe { Mmap::map(&file)? };
            let mut h = Header(&map);
            ensure!(h.take(4)? == b"GGUF" && h.u32()? == 3, "expected GGUF v3");
            let nt = h.u64()?;
            let nk = h.u64()?;
            ensure!(
                nt <= 4096 && nk <= 4096,
                "unexpected tensor or metadata count"
            );
            for _ in 0..nk {
                let name = h.string()?;
                h.field(name, &mut model)?;
            }
            let mut entries = vec![];
            for _ in 0..nt {
                let name = h.string()?.to_owned();
                let rank = h.u32()?;
                ensure!((1..=4).contains(&rank), "invalid tensor rank");
                let mut dims = Vec::new();
                let mut size = 1usize;
                for _ in 0..rank {
                    let n = usize::try_from(h.u64()?)?;
                    ensure!(n > 0, "empty tensor {name}");
                    size = size.checked_mul(n).context("tensor size overflow")?;
                    dims.push(n);
                }
                let kind = h.u32()?;
                let (block, bytes) = match kind {
                    F32 => (1, 4),
                    BF16 => (1, 2),
                    Q8 => (32, 34),
                    Q2K => (256, 84),
                    Q4K => (256, 144),
                    IQ4NL => (32, 18),
                    _ => bail!("unsupported {name} format {kind}"),
                };
                ensure!(dims[0] % block == 0, "unaligned matrix {name}");
                let bytes = (size / block)
                    .checked_mul(bytes)
                    .context("tensor bytes overflow")?;
                entries.push((
                    name,
                    Tensor {
                        dims,
                        kind,
                        bytes,
                        file: model.maps.len(),
                        offset: usize::try_from(h.u64()?)?,
                    },
                ));
            }
            let base = (map.len() - h.0.len()).next_multiple_of(32);
            for (name, mut t) in entries {
                t.offset = t.offset.checked_add(base).context("tensor offset")?;
                ensure!(
                    t.offset <= map.len() && t.bytes <= map.len() - t.offset,
                    "truncated tensor {name}"
                );
                ensure!(model.tensors.insert(name, t).is_none(), "duplicate tensor");
            }
            model.maps.push(map);
            model.files.push(file);
        }
        ensure!(
            model.multipliers.len() == 3 && model.offsets.len() == 16 && model.sizes.len() == 16,
            "invalid PLE metadata"
        );
        ensure!(
            model.indexer == [4, 128, 2048]
                && model
                    .pool_ratios
                    .iter()
                    .copied()
                    .eq([0, 0, 0, 4].into_iter().cycle().take(super::LAYERS)),
            "expected Qwen4 sparse attention with four 128-channel heads, top 2048 and four-token pools"
        );
        for (&start, &count) in model.offsets.iter().zip(&model.sizes) {
            ensure!(
                count != 0 && start.checked_add(count).is_some_and(|n| n <= 160003584),
                "invalid PLE rows"
            );
        }
        Ok(model)
    }

    /// Release the old views after copying weights to host-visible banks.
    /// This lets Windows trim file pages without paging out the live model.
    pub fn release_views(&mut self) -> Result<()> {
        for (map, file) in self.maps.iter_mut().zip(&self.files) {
            // SAFETY: same immutable handles as open(), no outstanding borrows.
            *map = unsafe { Mmap::map(file)? };
        }
        Ok(())
    }

    pub fn data(&self, name: &str, dims: &[usize], kind: u32) -> Result<&[u8]> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            t.dims == dims && t.kind == kind,
            "unexpected {name}: {:?}, type {}",
            t.dims,
            t.kind
        );
        Ok(&self.maps[t.file][t.offset..t.offset + t.bytes])
    }

    pub(super) fn token_block(&self, token: usize) -> Result<&[u8]> {
        ensure!(token < 248320, "invalid token id");
        let table = self.data("token_embd.weight", &[2048, 248320], Q8)?;
        Ok(&table[token * 2176..][..2176])
    }

    pub fn embedding(&self, token: usize) -> Result<Vec<f32>> {
        let mut input = Vec::with_capacity(2048);
        for block in self.token_block(token)?.chunks_exact(34) {
            let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
            input.extend(block[2..].iter().map(|&b| b as i8 as f32 * scale));
        }
        Ok(input)
    }

    #[cfg(test)]
    pub fn embeddings(&self, tokens: &[u32], pos: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let token = tokens[pos] as usize;
        let input = self.embedding(token)?;
        const LEVELS: [f32; 16] = [
            -127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89.,
            113.,
        ];
        let mut extra = Vec::with_capacity(2048);
        for row in self.ple_blocks(tokens, pos)? {
            for block in row.chunks_exact(18) {
                let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
                for shift in [0, 4] {
                    extra.extend(
                        block[2..]
                            .iter()
                            .map(|&b| LEVELS[((b >> shift) & 15) as usize] * scale),
                    );
                }
            }
        }
        Ok((input, extra))
    }

    pub(super) fn ple_blocks(&self, tokens: &[u32], pos: usize) -> Result<[&[u8]; 16]> {
        const EOS: u32 = 248044;
        let token = tokens[pos];
        let ple = self.data("per_layer_token_embd.weight", &[128, 160003584], IQ4NL)?;
        let mut blocks = [&[][..]; 16];
        let mut hash = (token as u64).wrapping_mul(self.multipliers[0]);
        let mut cut = false;
        for distance in 1..=2 {
            let prev = if cut || pos < distance {
                EOS
            } else {
                tokens[pos - distance]
            };
            cut = prev == EOS;
            hash ^= (prev as u64).wrapping_mul(self.multipliers[distance]);
            let start = (distance - 1) * 8;
            for (i, block) in blocks[start..start + 8].iter_mut().enumerate() {
                let head = start + i;
                let row = (hash % self.sizes[head] + self.offsets[head]) as usize;
                *block = &ple[row * 72..][..72];
            }
        }
        Ok(blocks)
    }
}

// Dense Q8_0 only. A 256-weight stripe contains eight 34-byte blocks.
// Keep the original byte count and move the eight FP16 scales together
// after the codes so each lane reads a naturally aligned word. Token
// embeddings and streamed Q2_K/Q4_K experts keep their file layouts.
pub(super) fn pack_dense_q8(source: &[u8], destination: &mut [u8]) {
    const BYTES: usize = 8 * 34;
    assert_eq!(source.len(), destination.len());
    assert!(source.len().is_multiple_of(BYTES));
    for (src, dst) in source
        .as_chunks::<BYTES>()
        .0
        .iter()
        .zip(destination.as_chunks_mut::<BYTES>().0)
    {
        for i in 0..8 {
            dst[i * 32..(i + 1) * 32].copy_from_slice(&src[i * 34 + 2..(i + 1) * 34]);
            dst[256 + i * 2..258 + i * 2].copy_from_slice(&src[i * 34..i * 34 + 2]);
        }
    }
}

#[test]
fn dense_q8_preserves_codes_and_scales() {
    let bytes: Vec<u8> = (0..3 * 8 * 34).map(|i| (i * 127 + i / 64) as u8).collect();
    let mut out = vec![0; bytes.len()];
    pack_dense_q8(&bytes, &mut out);
    for (i, block) in bytes.chunks_exact(34).enumerate() {
        let stripe = &out[i / 8 * 272..];
        let code = (i % 8) * 32;
        let scale = 256 + (i % 8) * 2;
        assert_eq!(&stripe[code..code + 32], &block[2..]);
        assert_eq!(&stripe[scale..scale + 2], &block[..2]);
    }
}
