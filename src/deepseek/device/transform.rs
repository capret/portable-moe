//! Device intermediates for one incremental attention block. The residual
//! stays on the GPU between ordinary layers. Both stream projections
//! return wide products and the inputs for the ordered host RMS reduction.
use super::{
    CHUNK, Device, Key, MAX_VALUES, Packed,
    chunks::{Batch, batch_limits},
    try_storage, window_layout,
};
use crate::deepseek::{
    WIDTH, WINDOW,
    compression::{HEAD, TOPK},
    math::{Coefficients, Mixing, Rotary},
    shared::Selection,
    weights::Weights,
};
use anyhow::{Result, ensure};
use safetensors::Dtype;
use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoder, ComputePipeline};

const MIX_WORDS: usize = 24 * 5;
const PACKED: usize = 2 * WIDTH;

// Restore stream order before the host computes the sum of squares.
pub(super) fn unpack_streams(words: &[f32]) -> Result<Vec<f32>> {
    ensure!(words.len() == PACKED, "missing packed DeepSeek streams");
    let mut values = vec![0.; 4 * WIDTH];
    for (src, dst) in words
        .chunks_exact(WIDTH)
        .zip(values.chunks_exact_mut(2 * WIDTH))
    {
        for (i, &word) in src.iter().enumerate() {
            dst[i] = f32::from_bits(word.to_bits() << 16);
            dst[i + WIDTH] = f32::from_bits(word.to_bits() & 0xffff0000);
        }
    }
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite residual stream"
    );
    Ok(values)
}

pub struct RoutedInput {
    pub attention: Vec<f32>,
    pub mixing: Coefficients,
    pub logits: Vec<f32>,
}

pub(super) struct Vectors {
    residual: Buffer,
    coeff: Buffer,
    forward: Buffer,
    inverse: Buffer,
    a: Buffer,
    b: Buffer,
    c: Buffer,
    params: [Buffer; 8],
}

impl Vectors {
    fn new(dev: &Device) -> Result<Self> {
        let gpu = &dev.gpu.raw_device;
        Ok(Self {
            residual: try_storage(
                gpu,
                "four streams and packed copy",
                (4 * WIDTH + PACKED) * 4,
            )?,
            coeff: try_storage(gpu, "stream coefficients and update", (24 + WIDTH) * 4)?,
            forward: try_storage(gpu, "forward rotation", 64 * 4)?,
            inverse: try_storage(gpu, "inverse rotation", 64 * 4)?,
            a: try_storage(gpu, "attention A", (7 * WIDTH).max(MAX_VALUES) * 4)?,
            b: try_storage(gpu, "attention B", MAX_VALUES * 4)?,
            c: try_storage(gpu, "attention latent", 1280 * 4)?,
            params: std::array::from_fn(|_| {
                gpu.create_buffer(&BufferDescriptor {
                    label: Some("attention constants"),
                    size: 16,
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            }),
        })
    }
}

struct Pass<'a> {
    dev: &'a Device,
    v: &'a Vectors,
    enc: CommandEncoder,
    jobs: usize,
    terms: usize,
    bytes: usize,
    read: u64,
}

impl<'a> Pass<'a> {
    fn new(dev: &'a Device, v: &'a Vectors) -> Self {
        Self {
            dev,
            v,
            enc: dev
                .gpu
                .raw_device
                .create_command_encoder(&Default::default()),
            jobs: 0,
            terms: 0,
            bytes: 0,
            read: 0,
        }
    }

    fn dispatch(
        &mut self,
        pipeline: &ComputePipeline,
        buffers: [&Buffer; 4],
        args: [u32; 4],
        groups: usize,
    ) {
        let params = &self.v.params[self.jobs];
        self.dev
            .gpu
            .queue
            .write_buffer(params, 0, bytemuck::bytes_of(&args));
        let [x, w, aux, out] = buffers;
        self.dev
            .encode(&mut self.enc, pipeline, [x, w, aux, out, params], groups);
        self.jobs += 1;
    }

    fn norm(&mut self, input: &Buffer, weight: &MatrixNorm, out: &Buffer, mode: u32) {
        self.dispatch(
            &self.dev.normalize,
            [input, &weight.data, &self.v.coeff, out],
            [weight.width as u32, mode, 0, 0],
            1,
        );
    }

    fn transform(
        &mut self,
        input: &Buffer,
        out: &Buffer,
        [count, head]: [usize; 2],
        angles: Option<&Buffer>,
        fp8: bool,
        offset: usize,
    ) {
        self.dispatch(
            &self.dev.transform,
            [
                input,
                angles.unwrap_or(&self.dev.empty),
                &self.dev.empty,
                out,
            ],
            [
                head as u32,
                u32::from(angles.is_some()),
                u32::from(fp8),
                offset as u32,
            ],
            count / 32,
        );
    }

    fn project(
        &mut self,
        packed: &Packed<'_>,
        input: &Buffer,
        out: &Buffer,
        first: usize,
        rows: usize,
        src: usize,
    ) -> Result<()> {
        let chunk = packed.chunk(first, rows);
        let cols = chunk.key.shape[1];
        self.terms += rows * cols;
        self.bytes += chunk.data.len() + chunk.scales.map_or(0, <[u8]>::len);
        let m = self.dev.projection_weight(chunk, self.jobs)?;
        self.dispatch(
            &self.dev.fixed,
            [input, &m.data, &m.scales, out],
            [cols as u32, first as u32, 8, 5 + src as u32],
            rows,
        );
        Ok(())
    }

    fn mixing(&mut self, mix: &Mixing, out: &Buffer) {
        let m = &mix.projection;
        self.terms += m.cols * m.rows;
        self.bytes += m.cols * m.rows * 4;
        self.dispatch(
            &self.dev.fixed,
            [&self.v.residual, &m.data, &m.scales, out],
            [m.cols as u32, m.rows as u32, m.bits, 1],
            m.rows,
        );
    }

    fn read(&mut self, buf: &Buffer, count: usize) {
        self.read_from(buf, 0, count);
    }

    fn read_from(&mut self, buf: &Buffer, start: usize, count: usize) {
        let size = (count * 4) as u64;
        self.enc.copy_buffer_to_buffer(
            buf,
            (start * 4) as u64,
            &self.dev.readback,
            self.read,
            size,
        );
        self.read += size;
    }

    fn submit(self) -> Result<Vec<f32>> {
        let (jobs, bytes, terms) = batch_limits(self.dev.dispatch_pause_ms != 0);
        ensure!(
            self.jobs <= jobs
                && self.bytes <= bytes
                && self.terms <= terms
                && self.read <= self.dev.readback.size(),
            "attention batch exceeds work limits"
        );
        let mut work = self.dev.work.get();
        work.peak_projection_terms = work.peak_projection_terms.max(self.terms);
        self.dev.work.set(work);
        self.dev.submit(self.enc, self.jobs, self.read)
    }
}

struct MatrixNorm {
    data: Buffer,
    width: usize,
}

impl Device {
    fn vectors(&self) -> Result<&Vectors> {
        if self.vectors.get().is_none() {
            let _ = self.vectors.set(Vectors::new(self)?);
        }
        Ok(self.vectors.get().unwrap())
    }

    fn norm_weight(&self, w: &Weights<'_>, name: &str, width: usize) -> Result<MatrixNorm> {
        let m = self.weight(
            Key {
                layer: Some(w.layer),
                name: name.into(),
                first: 0,
                shape: [1, width],
                bits: 16,
            },
            w.bytes(name, &[width], Dtype::BF16)?,
            None,
        )?;
        Ok(MatrixNorm {
            data: m.data,
            width,
        })
    }

    fn write(&self, buf: &Buffer, values: &[f32]) {
        self.gpu
            .queue
            .write_buffer(buf, 0, bytemuck::cast_slice(values));
    }

    // Project directly into consecutive rows of an activation buffer.
    // The eight wo_a input groups have different 4,096-channel offsets.
    fn projection(
        &self,
        w: &Weights<'_>,
        name: &str,
        [rows, cols, groups]: [usize; 3],
        input: &Buffer,
        out: &Buffer,
    ) -> Result<()> {
        ensure!(
            groups > 0
                && rows.is_multiple_of(groups)
                && (rows / groups).is_multiple_of(CHUNK)
                && groups * cols <= MAX_VALUES
                && rows <= MAX_VALUES,
            "invalid attention projection geometry"
        );
        let matrix = Packed::load(w, name, [rows, cols], false)?;
        let v = self.vectors()?;
        let mut first = 0;
        while first < rows {
            let mut pass = Pass::new(self, v);
            let mut batch = Batch::default();
            while first < rows {
                let n = CHUNK.min(rows - first);
                let bytes = n * cols + n * cols / 1024;
                if !batch.fits(n, cols, bytes, self.dispatch_pause_ms != 0) {
                    break;
                }
                let offset = first / (rows / groups) * cols;
                pass.project(&matrix, input, out, first, n, offset)?;
                batch.record(n, cols, bytes);
                first += n;
            }
            ensure!(pass.jobs > 0, "oversize attention matrix chunk");
            pass.submit()?;
        }
        Ok(())
    }

    // Embedding and Engram start with host streams. Other blocks consume
    // the preceding expert output in place. Their read also completes
    // the previous layer's diagnostic trace.
    pub fn prepare_attention(
        &self,
        w: &Weights<'_>,
        (streams, pre): (&mut Vec<f32>, [f32; 4]),
        ring: &Buffer,
        pos: usize,
        rope: &Rotary,
        (read_shared, read_index): (bool, bool),
    ) -> Result<(Coefficients, Vec<f32>, Vec<f32>)> {
        let resident = super::carries_streams(w.layer);
        ensure!(
            streams.len() == (if resident { 0 } else { 4 * WIDTH })
                && ring.size() as usize == super::SINK_OFFSET + 64 * 4,
            "invalid attention input"
        );
        let v = self.vectors()?;
        if !resident {
            self.write(&v.residual, streams);
        }
        self.write(&v.coeff, &pre);
        self.write(&v.forward, rope.factors(pos, false).as_flattened());
        let mut pass = Pass::new(self, v);
        pass.norm(
            &v.residual,
            &self.norm_weight(w, "attn_norm.weight", WIDTH)?,
            &v.a,
            1,
        );
        pass.transform(&v.a, &v.b, [WIDTH, WIDTH], None, true, 0);
        let kv = Packed::load(w, "attn.wkv", [HEAD, WIDTH], false)?;
        pass.project(&kv, &v.b, &self.output, 0, HEAD, 0)?;
        pass.norm(
            &self.output,
            &self.norm_weight(w, "attn.kv_norm.weight", HEAD)?,
            &v.c,
            0,
        );
        pass.submit()?;

        let mut pass = Pass::new(self, v);
        pass.transform(
            &v.c,
            ring,
            [HEAD, HEAD],
            Some(&v.forward),
            true,
            (pos % WINDOW) * HEAD,
        );
        let query = Packed::load(w, "attn.wq_a", [1280, WIDTH], false)?;
        pass.project(&query, &v.b, &self.output, 0, CHUNK, 0)?;
        pass.project(&query, &v.b, &self.output, CHUNK, 1280 - CHUNK, 0)?;
        pass.norm(
            &self.output,
            &self.norm_weight(w, "attn.q_norm.weight", 1280)?,
            &v.c,
            0,
        );
        pass.submit()?;

        let mut pass = Pass::new(self, v);
        pass.transform(&v.c, &v.b, [1280, 1280], None, true, 0);
        let mix = Mixing::load(self, w, "attn")?;
        pass.mixing(&mix, &self.output);
        pass.read(&self.output, MIX_WORDS);
        if resident {
            pass.read_from(&v.residual, 4 * WIDTH, PACKED);
        }
        if read_shared {
            pass.read(&v.a, WIDTH);
            if read_index {
                pass.read(&v.b, 1280);
            }
        }
        let values = pass.submit()?;
        let (dot, mut rest) = values.split_at(MIX_WORDS);
        if resident {
            *streams = unpack_streams(&rest[..PACKED])?;
            rest = &rest[PACKED..];
        }
        let a = mix.finish(streams, &Self::wide_products(dot));
        let (x, latent) = rest.split_at(if read_shared { WIDTH } else { 0 });
        Ok((a, x.to_vec(), latent.to_vec()))
    }

    pub fn finish_attention(
        &self,
        w: &Weights<'_>,
        a: &Coefficients,
        ring: &Buffer,
        pos: usize,
        rope: &Rotary,
        (selection, capture): (Option<Selection<'_>>, bool),
    ) -> Result<RoutedInput> {
        let v = self.vectors()?;
        self.projection(w, "attn.wq_b", [64 * HEAD, 1280, 1], &v.b, &v.a)?;
        let (count, first) = window_layout(pos + 1);
        let (shared, n, offset) =
            selection.map_or((&self.empty, 0, 0), |s| (s.buffer, s.count, s.offset_words));
        ensure!(
            n as usize <= TOPK && (u64::from(offset) + u64::from(n)) * 4 <= shared.size(),
            "invalid compressed selection"
        );
        self.write(&v.forward, rope.factors(pos, false).as_flattened());
        self.write(&v.inverse, rope.factors(pos, true).as_flattened());
        let mut pass = Pass::new(self, v);
        pass.transform(&v.a, &v.b, [MAX_VALUES, HEAD], Some(&v.forward), false, 0);
        pass.dispatch(
            &self.window,
            [&v.b, ring, shared, &self.output],
            [count as u32, n, offset, first as u32],
            64,
        );
        pass.transform(
            &self.output,
            &v.a,
            [MAX_VALUES, HEAD],
            Some(&v.inverse),
            true,
            0,
        );
        pass.submit()?;

        self.projection(w, "attn.wo_a", [8192, 4096, 8], &v.a, &v.b)?;
        let mut pass = Pass::new(self, v);
        pass.transform(&v.b, &v.a, [8192, 8192], None, true, 0);
        pass.submit()?;
        self.projection(w, "attn.wo_b", [WIDTH, 8192, 1], &v.a, &self.output)?;

        // Expand the attention update, collapse with its learned pre
        // coefficients, and normalize the FFN input in one workgroup.
        self.write(&v.coeff, &a.packed());
        let mut pass = Pass::new(self, v);
        pass.enc
            .copy_buffer_to_buffer(&self.output, 0, &v.coeff, 24 * 4, (WIDTH * 4) as u64);
        pass.norm(
            &v.residual,
            &self.norm_weight(w, "ffn_norm.weight", WIDTH)?,
            &v.a,
            2,
        );
        pass.enc.copy_buffer_to_buffer(
            &v.a,
            (WIDTH * 4) as u64,
            &v.residual,
            0,
            (WIDTH * 4 * 4) as u64,
        );
        // Project from the unquantized input. The fourth dispatch leaves
        // rounded FP8 values and integer FP4 coordinates in self.input.
        let mix = Mixing::load(self, w, "ffn")?;
        pass.mixing(&mix, &v.b);
        let gate = w.unscaled(self, "ffn.gate.weight", [384, WIDTH], Dtype::BF16)?;
        pass.terms += WIDTH * 384;
        pass.bytes += WIDTH * 384 * 2;
        pass.dispatch(
            &self.fixed,
            [&v.a, &gate.data, &gate.scales, &v.c],
            [WIDTH as u32, 384, 16, 0],
            384,
        );
        pass.dispatch(
            &self.expert_input,
            [&v.a, &self.empty, &self.empty, &self.input],
            [0, WIDTH as u32, 0, 0],
            WIDTH / 32,
        );
        pass.read(&v.b, MIX_WORDS);
        pass.read_from(&v.a, 5 * WIDTH, PACKED);
        pass.read(&v.c, 384);
        if capture {
            pass.read(&self.output, WIDTH);
        }
        let values = pass.submit()?;
        let (dot, rest) = values.split_at(MIX_WORDS);
        let (words, rest) = rest.split_at(PACKED);
        let (logits, attention) = rest.split_at(384);
        let streams = unpack_streams(words)?;
        Ok(RoutedInput {
            attention: attention.to_vec(),
            mixing: mix.finish(&streams, &Self::wide_products(dot)),
            logits: logits.to_vec(),
        })
    }

    // Pooling uses host FP64 exponentials. The resulting 512 values
    // stay on device through both norms, the index projection and RoPE.
    // B still belongs to the query projection.
    pub fn compressed_pair(
        &self,
        w: &Weights<'_>,
        values: &[f32],
        rope: &Rotary,
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        use crate::deepseek::compression::INDEX_HEAD;
        ensure!(values.len() == HEAD, "invalid compressed latent");
        let v = self.vectors()?;
        let m = w.unscaled(
            self,
            "attn.indexer.wk.weight",
            [INDEX_HEAD, HEAD],
            Dtype::BF16,
        )?;
        self.write(&self.input, values);
        self.write(&v.forward, rope.factors(pos, false).as_flattened());
        let mut pass = Pass::new(self, v);
        pass.norm(
            &self.input,
            &self.norm_weight(w, "attn.compressor.norm.weight", HEAD)?,
            &v.a,
            0,
        );
        pass.bytes += INDEX_HEAD * HEAD * 2;
        pass.terms += INDEX_HEAD * HEAD;
        pass.dispatch(
            &self.fixed,
            [&v.a, &m.data, &m.scales, &v.c],
            [HEAD as u32, 0, 16, 2],
            INDEX_HEAD,
        );
        pass.norm(
            &v.c,
            &self.norm_weight(w, "attn.indexer.k_norm.weight", INDEX_HEAD)?,
            &self.input,
            0,
        );
        if self.dispatch_pause_ms != 0 {
            pass.submit()?;
            pass = Pass::new(self, v);
        }
        pass.transform(&v.a, &self.output, [HEAD, HEAD], Some(&v.forward), false, 0);
        pass.transform(
            &self.input,
            &v.c,
            [INDEX_HEAD, INDEX_HEAD],
            Some(&v.forward),
            false,
            0,
        );
        pass.read(&self.output, HEAD);
        pass.read(&v.c, INDEX_HEAD);
        let mut kv = pass.submit()?;
        let key = kv.split_off(HEAD);
        Ok((kv, key))
    }

    pub fn rotate_aux(
        &self,
        x: &[f32],
        head: usize,
        rope: &Rotary,
        pos: usize,
    ) -> Result<Vec<f32>> {
        let v = self.vectors()?;
        ensure!(
            matches!(head, 128 | 512) && x.len().is_multiple_of(head) && x.len() <= MAX_VALUES,
            "invalid auxiliary rotation"
        );
        self.write(&self.input, x);
        self.write(&v.forward, rope.factors(pos, false).as_flattened());
        let mut pass = Pass::new(self, v);
        pass.transform(
            &self.input,
            &self.output,
            [x.len(), head],
            Some(&v.forward),
            false,
            0,
        );
        pass.read(&self.output, x.len());
        pass.submit()
    }

    // Hand off all streams to the next block without a host round trip.
    // Engram and the vocabulary head still require host-side values.
    pub(super) fn expand_ffn(
        &self,
        enc: &mut CommandEncoder,
        f: &Coefficients,
        carry: bool,
    ) -> Result<u64> {
        let v = self.vectors()?;
        self.write(&v.coeff, &f.packed());
        enc.copy_buffer_to_buffer(&self.output, 0, &v.coeff, 24 * 4, (WIDTH * 4) as u64);
        self.gpu.queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&[WIDTH as u32, 3, 0, 0]),
        );
        self.encode(
            enc,
            &self.normalize,
            [&v.residual, &self.empty, &v.coeff, &v.a, &self.params],
            1,
        );
        if carry {
            enc.copy_buffer_to_buffer(
                &v.a,
                (WIDTH * 4) as u64,
                &v.residual,
                0,
                ((4 * WIDTH + PACKED) * 4) as u64,
            );
            Ok(0)
        } else {
            let bytes = (PACKED * 4) as u64;
            enc.copy_buffer_to_buffer(&v.a, (5 * WIDTH * 4) as u64, &self.readback, 0, bytes);
            Ok(bytes)
        }
    }
}

#[cfg(test)]
mod tests;
