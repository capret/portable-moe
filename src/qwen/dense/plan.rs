//! Describe each tensor once. Validation, memory planning and execution all
//! consume the same ordered list, including the separate output head.
use super::super::gguf::{Checkpoint, F32, Q3K, Q4K, Q5K, Q6K};
use anyhow::{Result, ensure};

pub const WIDTH: usize = 5120;
pub const VOCAB: usize = 248320;
pub const LAYERS: usize = 64;
pub const KV_WORDS: usize = 2048;
const FFN: usize = 17408;
const INNER: usize = 6144;
const CONV: usize = 10240;
const HEADS: usize = 48;
const DELTA: usize = CONV * 3;
pub const RECURRENT_WORDS: usize = DELTA + HEADS * 128 * 128;

// Each layer reuses the workspace. Attention and DeltaNet never run
// together, so their projections can overlap.
pub const POSITION: usize = 0;
pub const STREAM: usize = POSITION + 1;
const NORM: usize = STREAM + WIDTH;
const QKV: usize = NORM + WIDTH;
const Z: usize = QKV + CONV;
const KEY: usize = QKV + 2 * INNER;
const BETA: usize = Z + INNER;
const ALPHA: usize = BETA + HEADS;
const ATTN: usize = ALPHA + HEADS;
const GATE: usize = ATTN + INNER;
const UP: usize = GATE + FFN;
const LOGITS: usize = UP + FFN;
pub const RESULT: usize = LOGITS + VOCAB + 32 * 128;

pub fn shader() -> String {
    let mut source = format!(
        "const WIDTH={WIDTH}u; const STRIDE={}u; const POSITION={POSITION}u;
        const STREAM={STREAM}u; const NORM={NORM}u; const QKV={QKV}u;
        const DELTA={DELTA}u; const Z={Z}u; const KEY={KEY}u;
        const BETA={BETA}u; const ALPHA={ALPHA}u; const ATTN={ATTN}u;
        const GATE={GATE}u; const UP={UP}u; const LOGITS={LOGITS}u;\n",
        RESULT + 1
    );
    source.push_str(concat!(
        include_str!("../kernels/common.wgsl"),
        "\n",
        include_str!("../kernels/hybrid.wgsl"),
        "\n",
        include_str!("../kernels/kquant.wgsl"),
        "\n",
        include_str!("../kernels/full_attention.wgsl"),
        "\n",
        include_str!("../kernels/select.wgsl"),
        "\n",
        include_str!("projection.wgsl"),
        "\n",
        include_str!("hybrid.wgsl"),
    ));
    source.replace("RESULT_OFFSET", &RESULT.to_string())
}

pub fn attention(i: usize) -> bool {
    (i + 1).is_multiple_of(4)
}

pub struct Op<'a> {
    pub entry: &'static str,
    pub groups: usize,
    pub args: [u32; 4],
    pub kind: u32,
    pub data: &'a [u8],
}

struct Builder<'a> {
    weights: &'a Checkpoint,
    prefix: String,
    ops: Vec<Op<'a>>,
}

impl<'a> Builder<'a> {
    fn kernel(&mut self, entry: &'static str, groups: usize, arg: u32) {
        self.ops.push(Op {
            entry,
            groups,
            args: [arg, 0, 0, 0],
            kind: F32,
            data: &[],
        });
    }

    fn vector(
        &mut self,
        entry: &'static str,
        groups: usize,
        name: &str,
        shape: &[usize],
    ) -> Result<()> {
        let data = self
            .weights
            .data(&format!("{}{name}", self.prefix), shape, F32)?;
        self.ops.push(Op {
            entry,
            groups,
            args: [u32::from(name == "attn_k_norm.weight"), 0, 0, 0],
            kind: F32,
            data,
        });
        Ok(())
    }

    fn matrix(
        &mut self,
        name: &str,
        src: usize,
        cols: usize,
        dst: usize,
        rows: usize,
    ) -> Result<()> {
        let name = format!("{}{name}.weight", self.prefix);
        let (kind, data) = self.weights.raw(&name, &[cols, rows])?;
        ensure!(
            matches!(kind, F32 | Q3K | Q4K | Q5K | Q6K),
            "unsupported dense matrix type {kind} for {name}"
        );
        self.ops.push(Op {
            entry: "project",
            groups: rows,
            args: [
                src as u32,
                dst as u32,
                (cols / 256) as u32,
                u32::from(dst == STREAM),
            ],
            kind,
            data,
        });
        Ok(())
    }

    fn recurrent(&mut self) -> Result<()> {
        self.matrix("attn_qkv", NORM, WIDTH, QKV, CONV)?;
        self.matrix("attn_gate", NORM, WIDTH, Z, INNER)?;
        self.matrix("ssm_beta", NORM, WIDTH, BETA, HEADS)?;
        self.matrix("ssm_alpha", NORM, WIDTH, ALPHA, HEADS)?;
        self.vector("conv", CONV / 64, "ssm_conv1d.weight", &[4, CONV])?;
        self.kernel("l2_norm", 32, 0);
        self.vector("time_step", 1, "ssm_dt.bias", &[HEADS])?;
        self.vector("delta", HEADS, "ssm_a", &[HEADS])?;
        self.vector("norm_gate", HEADS, "ssm_norm.weight", &[128])?;
        self.matrix("ssm_out", ATTN, INNER, STREAM, WIDTH)
    }

    fn causal(&mut self) -> Result<()> {
        self.matrix("attn_q", NORM, WIDTH, QKV, 2 * INNER)?;
        self.matrix("attn_k", NORM, WIDTH, KEY, 1024)?;
        self.matrix("attn_v", NORM, WIDTH, KEY + 1024, 1024)?;
        self.vector("rope", 24, "attn_q_norm.weight", &[256])?;
        self.vector("rope", 4, "attn_k_norm.weight", &[256])?;
        self.kernel("full_attention", 24, 0);
        self.matrix("attn_output", ATTN, INNER, STREAM, WIDTH)
    }

    fn layer(&mut self, i: usize) -> Result<()> {
        self.vector("rms", 1, "attn_norm.weight", &[WIDTH])?;
        if attention(i) {
            self.causal()?;
        } else {
            self.recurrent()?;
        }
        self.vector("rms", 1, "post_attention_norm.weight", &[WIDTH])?;
        self.matrix("ffn_gate", NORM, WIDTH, GATE, FFN)?;
        self.matrix("ffn_up", NORM, WIDTH, UP, FFN)?;
        self.kernel("swiglu", FFN / 64, 0);
        self.matrix("ffn_down", GATE, FFN, STREAM, WIDTH)
    }

    fn head(&mut self) -> Result<()> {
        self.vector("rms", 1, "output_norm.weight", &[WIDTH])?;
        self.matrix("output", NORM, WIDTH, LOGITS, VOCAB)?;
        self.kernel("argmax", 128, 0);
        self.kernel("argmax", 1, 1);
        Ok(())
    }
}

pub struct Plan<'a> {
    pub layers: Vec<Vec<Op<'a>>>,
    pub head: Vec<Op<'a>>,
}

impl<'a> Plan<'a> {
    pub fn new(weights: &'a Checkpoint) -> Result<Self> {
        weights.data("token_embd.weight", &[WIDTH, VOCAB], Q4K)?;
        let mut builder = Builder {
            weights,
            prefix: String::new(),
            ops: Vec::new(),
        };
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            builder.prefix = format!("blk.{i}.");
            builder.layer(i)?;
            layers.push(std::mem::take(&mut builder.ops));
        }
        builder.prefix.clear();
        builder.head()?;
        Ok(Self {
            layers,
            head: builder.ops,
        })
    }

    pub fn weight_bytes(&self) -> u64 {
        self.layers
            .iter()
            .flatten()
            .chain(&self.head)
            .map(|op| op.data.len() as u64)
            .sum()
    }
}
