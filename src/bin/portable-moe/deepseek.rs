use super::CliResult;
use portable_moe::deepseek;
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

// Reject accidental repeats before starting a full replay. Still use
// create_new when writing, in case the path appeared during inference.
fn check_output(path: Option<&Path>) -> CliResult<()> {
    if let Some(path) = path
        && path.try_exists()?
    {
        return Err(format!("output already exists: {}", path.display()).into());
    }
    Ok(())
}

fn save(path: &Path, result: &impl serde::Serialize) -> CliResult<()> {
    let mut writer = BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    serde_json::to_writer(&mut writer, result)?;
    writer.flush()?;
    Ok(())
}

pub(super) fn decode(mut args: impl Iterator<Item = String>) -> CliResult<()> {
    let mut dir = PathBuf::from(deepseek::DEFAULT_DIR);
    let mut input = None;
    let mut ids = None;
    let mut output = None;
    let mut limit = 2;
    let mut use_gpu = false;
    let mut pause = None;
    let mut weight_cache_mib = None;
    while let Some(flag) = args.next() {
        if matches!(flag.as_str(), "--help" | "-h") {
            println!(
                "portable-moe deepseek-decode (--input REPLAY.json | --ids 0,19923,2058,3) [--backend cpu|wgpu] [--weight-cache-mib N] [--dispatch-pause-ms N] [--max-new-tokens N] [--dir PATH] [--output FILE.json]\n  Greedy decoding on CPU (default) or wgpu. Resume a saved replay or prefill from IDs.\n  wgpu budgets 25 ms per dispatch and sleeps after each batch. Pass 0 to disable pacing.\n  --weight-cache-mib caps adaptive GPU weight retention. Pass 0 to stream all weights.\n  The default two predictions require the optional --head-only and --decode-only weights.\n  The JSON summary reports first prediction and feedback timings. Disable pacing to measure decode rate.\n  --output records logits and new block outputs for numerical checks."
            );
            return Ok(());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--ids" => {
                ids = Some(
                    value
                        .split(',')
                        .map(str::parse)
                        .collect::<Result<Vec<u32>, _>>()?,
                )
            }
            "--output" => output = Some(PathBuf::from(value)),
            "--max-new-tokens" => limit = value.parse()?,
            "--weight-cache-mib" => {
                weight_cache_mib = Some(
                    value
                        .parse::<u32>()
                        .map_err(|_| "--weight-cache-mib expects a nonnegative whole number")?,
                )
            }
            "--backend" => {
                use_gpu = match value.as_str() {
                    "wgpu" => true,
                    "cpu" => false,
                    _ => return Err("--backend expects cpu or wgpu".into()),
                }
            }
            "--dispatch-pause-ms" => {
                pause = Some(value.parse::<u16>().map_err(
                    |_| "--dispatch-pause-ms expects a whole number from 0 through 65535",
                )?)
            }
            "--dir" => dir = PathBuf::from(value),
            _ => return Err(format!("unknown deepseek-decode option {flag}").into()),
        }
    }
    let prompt = match (input.as_deref(), ids.as_deref()) {
        (Some(path), None) => deepseek::Prompt::Replay(path),
        (None, Some(ids)) => deepseek::Prompt::Tokens(ids),
        _ => return Err("provide exactly one of --input or --ids".into()),
    };
    check_output(output.as_deref())?;
    let generation = if use_gpu {
        deepseek::decode_wgpu_with_cache(
            &dir,
            prompt,
            limit,
            output.is_some(),
            pause.unwrap_or(25),
            weight_cache_mib,
        )?
    } else {
        if weight_cache_mib.is_some() {
            return Err("--weight-cache-mib requires --backend wgpu".into());
        }
        if pause.is_some() {
            return Err("--dispatch-pause-ms requires --backend wgpu".into());
        }
        deepseek::decode(&dir, prompt, limit, output.is_some())?
    };
    if let Some(path) = output {
        save(&path, &generation)?;
    }
    let mut summary = serde_json::json!({
        "tokens": generation.tokens,
        "generated": generation.generated,
        "timing": generation.timing,
    });
    if let Some(report) = generation.wgpu {
        summary["wgpu"] = serde_json::to_value(report)?;
    }
    println!("{summary}");
    Ok(())
}

pub(super) fn head(mut args: impl Iterator<Item = String>) -> CliResult<()> {
    let mut dir = PathBuf::from(deepseek::DEFAULT_DIR);
    let mut input = None;
    let mut output = None;
    while let Some(flag) = args.next() {
        if matches!(flag.as_str(), "--help" | "-h") {
            println!(
                "portable-moe deepseek-head --input REPLAY.json [--dir PATH] [--output LOGITS.json]\n  Predict one token on the CPU from a complete deepseek-block trace.\n  Download the output weights with tools/fetch_deepseek_block.py --head-only."
            );
            return Ok(());
        }
        let path = PathBuf::from(
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))?,
        );
        match flag.as_str() {
            "--dir" => dir = path,
            "--input" => input = Some(path),
            "--output" => output = Some(path),
            _ => return Err(format!("unknown deepseek-head option {flag}").into()),
        }
    }
    check_output(output.as_deref())?;
    let trace = File::open(input.ok_or("deepseek-head requires --input REPLAY.json")?)?;
    let result = deepseek::predict_from_trace(&dir, BufReader::new(trace))?;
    if let Some(output) = output {
        save(&output, &result)?;
    }
    println!(
        "{}",
        serde_json::json!({
            "next_token": result.next_token,
            "logit": result.logits[result.next_token],
            "vocabulary_size": result.logits.len(),
        })
    );
    Ok(())
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> CliResult<()> {
    let mut dir = PathBuf::from(deepseek::DEFAULT_DIR);
    let mut output = None;
    let mut cache = None;
    let mut dispatch_pause_ms = 0;
    let mut layers = deepseek::BLOCKS;
    let mut ids = deepseek::REPLAY.to_vec();
    while let Some(flag) = args.next() {
        if matches!(flag.as_str(), "--help" | "-h") {
            println!(
                "portable-moe deepseek-block [--layers 1..40] [--dir PATH] [--expert-cache-mib N] [--dispatch-pause-ms N] [--ids 0,19923,2058,3] [--output FILE.json]\n  Checks the forty DeepSeek-V4.1-Flash-1017 text blocks by default. Run tools/fetch_deepseek_block.py for the weights.\n  The default input is BOS followed by Hello world! The fixture only covers this replay.\n  --dispatch-pause-ms waits after each GPU compute readback (0 by default). Block times include the wait.\n  --output saves all four streams and attention values for the independent numerical check."
            );
            return Ok(());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--layers" => layers = value.parse()?,
            "--dir" => dir = PathBuf::from(value),
            "--expert-cache-mib" => cache = Some(value.parse()?),
            "--dispatch-pause-ms" => {
                dispatch_pause_ms = value.parse::<u16>().map_err(
                    |_| "--dispatch-pause-ms expects a whole number from 0 through 65535",
                )?;
            }
            "--ids" => ids = value.split(',').map(str::parse).collect::<Result<_, _>>()?,
            "--output" => output = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown deepseek-block option {flag}").into()),
        }
    }
    check_output(output.as_deref())?;
    let result = deepseek::run_paced(&dir, &ids, cache, layers, dispatch_pause_ms)?;
    if let Some(output) = output {
        save(&output, &result)?;
    }
    let reports: Vec<_> = result.iter().map(|r| &r.report).collect();
    println!("{}", serde_json::to_string_pretty(&reports)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn existing_output_stops_a_repeat_before_inference() {
        let error = run(["--output", "Cargo.toml", "--layers", "0"]
            .map(String::from)
            .into_iter())
        .unwrap_err();
        assert!(error.to_string().contains("output already exists"));
    }

    #[test]
    fn decode_rejects_bad_backend_and_pacing_without_opening_a_device() {
        for (flag, value, msg) in [
            ("--backend", "other", "expects cpu or wgpu"),
            ("--weight-cache-mib", "-1", "nonnegative"),
            ("--weight-cache-mib", "0", "requires --backend wgpu"),
            ("--dispatch-pause-ms", "-1", "whole number"),
            ("--dispatch-pause-ms", "65536", "whole number"),
            ("--dispatch-pause-ms", "25", "requires --backend wgpu"),
        ] {
            let error =
                decode(["--ids", "0", flag, value].map(String::from).into_iter()).unwrap_err();
            assert!(error.to_string().contains(msg));
        }
        let error = decode(
            ["--backend", "wgpu", "--output", "Cargo.toml", "--ids", "0"]
                .map(String::from)
                .into_iter(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("output already exists"));
    }

    #[test]
    fn validates_pause_before_opening_the_adapter() {
        // --help terminates parsing before any device access.
        let check = |value: &str| {
            run(["--dispatch-pause-ms", value, "--help"]
                .map(String::from)
                .into_iter())
        };
        for valid in ["0", "10", "65535"] {
            check(valid).unwrap();
        }
        for invalid in ["-1", "0.5", "65536", ""] {
            assert!(
                check(invalid)
                    .unwrap_err()
                    .to_string()
                    .contains("--dispatch-pause-ms")
            );
        }
    }
}
