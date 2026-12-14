mod benchmark;
mod console;
mod deepseek;
mod native;
mod qwen;

use std::error::Error;

use burn_tensor::TensorData;
use portable_moe::gpu::{Gpu, TokenTensor};
use portable_moe::{Expert, Q4Matrix};

type CliResult<T> = Result<T, Box<dyn Error>>;

fn main() -> CliResult<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|s| s == "--adapter") {
        args.next();
        let index = args
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or("expected --adapter INDEX")?;
        portable_moe::gpu::select_adapter(index)?;
    }
    let command = args.next().unwrap_or_else(|| "check".into());
    if command == "adapters" {
        if args.next().is_some() {
            return Err("usage: portable-moe adapters".into());
        }
        let adapters = portable_moe::gpu::adapters();
        if adapters.is_empty() {
            return Err("no Vulkan adapters".into());
        }
        for (index, info) in adapters.iter().enumerate() {
            println!(
                "{index}  {}  {:?}  {:04x}:{:04x}",
                info.name, info.device_type, info.vendor, info.device
            );
        }
        return Ok(());
    }
    if command == "deepseek-block" {
        return deepseek::run(args);
    }
    if command == "deepseek-decode" {
        return deepseek::decode(args);
    }
    if command == "deepseek-head" {
        return deepseek::head(args);
    }
    if command == "native" {
        return native::run(args);
    }
    if command == "console" {
        return console::serve(args.collect());
    }
    if command == "qwen-expert" {
        let path = args.next().unwrap_or_else(|| qwen::DEFAULT_SLICE.into());
        if args.next().is_some() {
            return Err("usage: portable-moe qwen-expert [slice.safetensors]".into());
        }
        return qwen::run(std::path::Path::new(&path), |sample| {
            println!(
                "{}",
                serde_json::to_string(&sample).expect("finite benchmark values")
            );
        });
    }
    if args.next().is_some()
        || !matches!(
            command.as_str(),
            "info" | "check" | "bench" | "--help" | "-h"
        )
    {
        return Err("usage: portable-moe [--adapter INDEX] [adapters|info|check|bench|qwen-expert|deepseek-block|deepseek-head|deepseek-decode|native|console]".into());
    }
    if command == "--help" || command == "-h" {
        println!(
            "portable-moe [--adapter INDEX] [adapters|info|check|bench|qwen-expert|deepseek-block|deepseek-head|deepseek-decode|native|console]\n  adapters     List Vulkan device indices for separate workers\n  info         Show the Vulkan adapter\n  check        Compare GPU expert output with FP64 reference\n  bench        Time synthetic expert calls\n  qwen-expert  Validate extracted Qwen weights on this GPU\n  deepseek-block  Check DeepSeek-V4.1-Flash blocks 0 through 39 (see deepseek-block --help)\n  deepseek-head   Predict a token on the CPU from a DeepSeek block trace\n  deepseek-decode  Decode incrementally on CPU or wgpu from a trace or token IDs\n  native       Generate text on wgpu (see native --help)\n  console      Start the local monitoring console (see README)"
        );
        return Ok(());
    }
    let gpu = Gpu::open();
    println!(
        "Vulkan adapter: {} (vendor 0x{:04x})",
        gpu.name(),
        gpu.vendor()
    );
    match command.as_str() {
        "info" => {
            if let Some(b) = gpu.memory_budget() {
                if let Some(used) = b.dedicated_used_bytes {
                    println!(
                        "Dedicated adapter usage (all processes): {} MiB",
                        used >> 20
                    );
                }
                println!(
                    "Local heap {} MiB, Vulkan budget {} MiB, process {} MiB, available {} MiB",
                    b.heap_bytes >> 20,
                    b.budget_bytes >> 20,
                    b.usage_bytes >> 20,
                    b.available() >> 20
                );
            }
            println!("Shader FP16 enabled: {}", gpu.shader_f16());
            println!(
                "Experimental cooperative matrix support: {}",
                gpu.matrix_support()
            );
            println!(
                "Compatible matrix prefill: {}",
                gpu.matrix_prefill_supported()
            );
            for shape in gpu.matrix_shapes() {
                println!(
                    "  {}x{}x{} {:?} input, {:?} accumulator, saturating={}",
                    shape.m_size,
                    shape.n_size,
                    shape.k_size,
                    shape.ab_type,
                    shape.cr_type,
                    shape.saturating_accumulation
                );
            }
            Ok(())
        }
        "bench" => exercise(gpu, 1024, 1536, &[1, 32], true),
        _ => exercise(gpu, 319, 513, &[1, 7], false),
    }
}

fn exercise(
    gpu: &Gpu,
    width: usize,
    hidden: usize,
    batches: &[usize],
    bench: bool,
) -> CliResult<()> {
    let mut data = Generator(0x45ba_9832);
    let gate = data.weights(hidden, width)?;
    let up = data.weights(hidden, width)?;
    let down = data.weights(width, hidden)?;
    let dense = bench.then(|| benchmark::DenseExpert::new(gpu, &gate, &up, &down));
    let reference = Expert::new(gate, up, down)?;
    let expert = gpu.upload(&reference)?;
    println!(
        "SwiGLU expert: model={width} hidden={hidden} weight_bytes={}",
        reference.packed_bytes()
    );
    for &batch in batches {
        let values = data.values(batch * width, 1.0);
        let expected = reference.reference(&values)?;
        let input = TokenTensor::from_data(TensorData::new(values, [batch, width]), gpu.device());
        let packed_forward = || expert.forward(input.clone());
        let packed_error = benchmark::verify(packed_forward()?, &expected)?;
        println!("batch={batch:<2} packed max_abs_error={packed_error:.3e}");
        if let Some(dense) = &dense {
            let dense_forward = || Ok(dense.forward(input.clone()));
            let dense_error = benchmark::verify(dense_forward()?, &expected)?;
            println!("         dense max_abs_error={dense_error:.3e}");
            benchmark::measure(gpu, "packed Q4", packed_forward)?;
            benchmark::measure(gpu, "Burn FP32", dense_forward)?;
        }
    }
    Ok(())
}

/// Deterministic synthetic weights and inputs for comparable benchmark runs.
struct Generator(u32);

impl Generator {
    fn values(&mut self, count: usize, amplitude: f32) -> Vec<f32> {
        (0..count)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 17;
                self.0 ^= self.0 << 5;
                let unit = (self.0 >> 8) as f32 / 16_777_216.0;
                (2.0 * unit - 1.0) * amplitude
            })
            .collect()
    }

    fn weights(&mut self, rows: usize, cols: usize) -> portable_moe::Result<Q4Matrix> {
        Q4Matrix::quantize(
            rows,
            cols,
            &self.values(rows * cols, 1.5 / (cols as f32).sqrt()),
        )
    }
}
