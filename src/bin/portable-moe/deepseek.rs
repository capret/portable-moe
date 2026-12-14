use super::CliResult;
use portable_moe::deepseek;
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::PathBuf,
};

pub(super) fn run(mut args: impl Iterator<Item = String>) -> CliResult<()> {
    let mut dir = PathBuf::from(deepseek::DEFAULT_DIR);
    let mut output = None;
    let mut cache = None;
    let mut layers = deepseek::BLOCKS;
    let mut ids = deepseek::REPLAY.to_vec();
    while let Some(flag) = args.next() {
        if matches!(flag.as_str(), "--help" | "-h") {
            println!(
                "portable-moe deepseek-block [--layers 1..24] [--dir PATH] [--expert-cache-mib N] [--ids 0,19923,2058,3] [--output FILE.json]\n  Checks the first twenty-four DeepSeek-V4.1-Flash-1017 blocks by default. Run tools/fetch_deepseek_block.py for the weights.\n  The default input is BOS followed by Hello world! The fixture only covers this replay.\n  --output saves all four streams and attention values for the independent numerical check."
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
            "--ids" => ids = value.split(',').map(str::parse).collect::<Result<_, _>>()?,
            "--output" => output = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown deepseek-block option {flag}").into()),
        }
    }
    let result = deepseek::run(&dir, &ids, cache, layers)?;
    if let Some(output) = output {
        let mut writer = BufWriter::new(
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output)?,
        );
        serde_json::to_writer(&mut writer, &result)?;
        writer.flush()?;
    }
    let reports: Vec<_> = result.iter().map(|r| &r.report).collect();
    println!("{}", serde_json::to_string_pretty(&reports)?);
    Ok(())
}
