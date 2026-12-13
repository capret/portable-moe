use super::{Shared, now_ms};
use serde::Serialize;
use std::{
    collections::{BTreeMap, VecDeque},
    io::{BufRead, BufReader, Write},
    process::{Child, Command, Stdio},
    thread,
    time::Duration,
};

const EXE: &str = "artifacts/llama-b13171/llama-server.exe";
const MODEL: &str = "artifacts/qwen4-q2k/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf";

#[derive(Default, Serialize)]
pub(super) struct Engine {
    pub managed: bool,
    pub wanted: bool,
    pub running: bool,
    pub started: Option<u64>,
    pub error: Option<String>,
    pub port: u16,
    placement: Placement,
    #[serde(skip)]
    pub logs: VecDeque<String>,
    requests: VecDeque<RequestStats>,
    completed: u64,
    cache_prompts: Option<u64>,
    cache_mib: Option<f64>,
    #[serde(skip)]
    pending: BTreeMap<u64, RequestStats>,
}

#[derive(Default, Serialize)]
struct RequestStats {
    task: u64,
    slot: u64,
    time: u64,
    prompt: Option<u64>,
    output: Option<u64>,
    prefill: Option<f64>,
    decode: Option<f64>,
    elapsed: Option<f64>,
}

#[derive(Default, Serialize)]
struct Placement {
    layers: BTreeMap<u32, String>,
    overrides: BTreeMap<u32, String>,
    experts: Option<usize>,
    selected: Option<usize>,
    count: Option<u32>,
}

impl Placement {
    fn observe(&mut self, line: &str) {
        if let Some((_, assignment)) = line.split_once("load_tensors: layer ")
            && let Some((index, device)) = assignment.split_once(" assigned to device ")
            && let Ok(index) = index.trim().parse()
        {
            if index == 0 {
                // The auto-fit pass can load several candidate layouts.
                self.layers.clear();
                self.overrides.clear();
            }
            self.layers.insert(
                index,
                device.split(',').next().unwrap_or_default().to_owned(),
            );
        }
        if let Some((_, tensor)) = line.split_once("tensor blk.")
            && let Some((index, name)) = tensor.split_once('.')
            && name.contains("_exps.")
            && let Some((_, device)) = name.split_once("buffer type overridden to ")
            && let Ok(index) = index.parse()
        {
            self.overrides.insert(index, device.trim().to_owned());
        }
        if let Some((key, val)) = line.split_once(" = ") {
            match key.split_whitespace().last() {
                Some("n_expert") => self.experts = val.trim().parse().ok(),
                Some("n_expert_used") => self.selected = val.trim().parse().ok(),
                Some("n_layer") => self.count = val.trim().parse().ok(),
                _ => {}
            }
        }
    }
}

impl Engine {
    pub(super) fn reset_native(&mut self) {
        self.completed = 0;
        self.requests.clear();
    }
    pub(super) fn record_native(&mut self, run: &super::Run) {
        if let Some(t) = &run.timings {
            self.completed += 1;
            self.requests.push_front(RequestStats {
                task: run.id,
                slot: run.slot.unwrap_or(0) as u64,
                time: run.started,
                prompt: t.prompt_n,
                output: t.predicted_n,
                prefill: t.prompt_per_second,
                decode: t.predicted_per_second,
                elapsed: run.elapsed_ms.map(|v| v as f64),
            });
            self.requests.truncate(100);
        }
    }
    fn request_timing(&mut self, line: &str) {
        if let Some((_, cache)) = line.split_once("cache state: ")
            && let Some((count, size)) = cache.split_once(" prompts, ")
        {
            self.cache_prompts = count.parse().ok();
            self.cache_mib = size.split_whitespace().next().and_then(|s| s.parse().ok());
        }
        let Some((_, fields)) = line.split_once("print_timing: id") else {
            return;
        };
        let Some((slot, rest)) = fields.split_once("| task ") else {
            return;
        };
        let Some((task, timing)) = rest.split_once('|') else {
            return;
        };
        let (Ok(slot), Ok(task)) = (slot.trim().parse(), task.trim().parse()) else {
            return;
        };
        let Some((kind, values)) = timing.split_once('=') else {
            return;
        };
        let Some((ms, tail)) = values.split_once(" ms /") else {
            return;
        };
        let n = tail.split_whitespace().next().and_then(|v| v.parse().ok());
        let rate = tail
            .split_once("tokens per second")
            .and_then(|(s, _)| s.split_whitespace().last()?.parse().ok());
        let sample = self.pending.entry(task).or_default();
        match kind.trim() {
            "prompt eval time" => {
                sample.prompt = n;
                sample.prefill = rate;
            }
            "eval time" => {
                sample.output = n;
                sample.decode = rate;
            }
            "total time" => {
                let mut row = self.pending.remove(&task).unwrap_or_default();
                row.elapsed = ms.trim().parse().ok();
                row.task = task;
                row.slot = slot;
                row.time = now_ms();
                self.completed += 1;
                self.requests.push_front(row);
                self.requests.truncate(100);
            }
            _ => {}
        }
        while self.pending.len() > 128 {
            self.pending.pop_first();
        }
    }

    fn observe(&mut self, line: &str) -> bool {
        self.placement.observe(line);
        self.request_timing(line);
        // Debug messages include raw prompts, network bodies, and token-level traces.
        if !matches!(line.split_whitespace().nth(1), Some("I" | "W" | "E"))
            || [
                "update_slots: all slots are idle",
                "/metrics ",
                "/slots ",
                "/v1/models ",
                "/health ",
            ]
            .iter()
            .any(|s| line.contains(s))
        {
            return false;
        }
        self.logs.push_back(line.chars().take(1800).collect());
        while self.logs.len() > 300 {
            self.logs.pop_front();
        }
        true
    }
}

struct ManagedServer {
    child: Child,
    #[cfg(windows)]
    _job: std::os::windows::io::OwnedHandle,
}

// The OS releases the model's GPU memory even if the console window is closed.
#[cfg(windows)]
fn server_job(child: &Child) -> std::io::Result<std::os::windows::io::OwnedHandle> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows_sys::Win32::System::JobObjects::*;
    // SAFETY: the job is unnamed, the handle is owned exactly once and the
    // configuration pointer and process handle remain valid for both calls.
    unsafe {
        let raw = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if raw.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let job = OwnedHandle::from_raw_handle(raw);
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            raw,
            JobObjectExtendedLimitInformation,
            std::ptr::from_ref(&limits).cast(),
            std::mem::size_of_val(&limits) as u32,
        ) == 0
            || AssignProcessToJobObject(raw, child.as_raw_handle()) == 0
        {
            return Err(std::io::Error::last_os_error());
        }
        Ok(job)
    }
}

fn launch(port: u16, state: Shared) -> std::io::Result<ManagedServer> {
    let mut log = std::fs::File::create("artifacts/llama-server.log")?;
    let mut command = Command::new(EXE);
    command
        .args([
            "--model",
            MODEL,
            "--alias",
            "Qwen4-35B-A3B",
            "--device",
            "Vulkan0",
            "--fit",
            "on",
            "--fit-target",
            "1024",
            "--ctx-size",
            "4096",
            "--parallel",
            "1",
            "--reasoning",
            "off",
            "--metrics",
            "--slots",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--log-colors",
            "off",
            "--log-verbosity",
            "5",
            "--log-prefix",
            "--log-timestamps",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    hide_window(&mut command);
    let mut child = command.spawn()?;
    #[cfg(windows)]
    let job = server_job(&child).inspect_err(|_| {
        let _ = child.kill();
        let _ = child.wait();
    })?;
    let stderr = child.stderr.take().unwrap();
    thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if state.lock().unwrap().engine.observe(&line) {
                let _ = writeln!(log, "{line}");
            }
        }
    });
    Ok(ManagedServer {
        child,
        #[cfg(windows)]
        _job: job,
    })
}

fn hide_window(_cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        _cmd.creation_flags(0x08000000);
    }
}

pub(super) fn manage(state: Shared, port: u16) {
    thread::spawn(move || {
        let mut child: Option<ManagedServer> = None;
        loop {
            let wanted = state.lock().unwrap().engine.wanted;
            if !wanted && let Some(mut server) = child.take() {
                let _ = server.child.kill();
                let _ = server.child.wait();
                let mut s = state.lock().unwrap();
                s.engine.running = false;
                s.engine.started = None;
                s.engine.placement = Placement::default();
                s.upstream = Default::default();
            }
            if wanted && child.is_none() {
                {
                    let mut s = state.lock().unwrap();
                    s.engine = Engine {
                        managed: true,
                        wanted: true,
                        port,
                        ..Engine::default()
                    };
                }
                match launch(port, state.clone()) {
                    Ok(proc) => {
                        state.lock().unwrap().engine.running = true;
                        child = Some(proc);
                    }
                    Err(e) => {
                        let mut s = state.lock().unwrap();
                        s.engine.error = Some(e.to_string());
                        s.engine.wanted = false;
                    }
                }
            }
            if let Some(server) = child.as_mut()
                && let Ok(Some(status)) = server.child.try_wait()
            {
                let mut s = state.lock().unwrap();
                s.engine.error = Some(format!("llama-server exited ({status}). See logs."));
                s.engine.wanted = false;
                s.engine.running = false;
                s.engine.started = None;
                child = None;
            }
            thread::sleep(Duration::from_millis(250));
        }
    });
}

pub(super) fn hardware(state: Shared) {
    if !cfg!(windows) {
        return;
    }
    thread::spawn(move || {
        let mut command = Command::new("powershell.exe");
        command
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-File",
                "tools/hardware.ps1",
                "-ParentId",
                &std::process::id().to_string(),
            ])
            .stdout(Stdio::piped());
        hide_window(&mut command);
        let Ok(mut child) = command.spawn() else {
            return;
        };
        for line in BufReader::new(child.stdout.take().unwrap())
            .lines()
            .map_while(Result::ok)
        {
            if let Ok(data) = serde_json::from_str(&line) {
                state.lock().unwrap().hardware = data;
            }
        }
        let _ = child.wait();
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn placement_accounts_for_overrides_and_fit_retries() {
        let mut p = Placement::default();
        p.observe("load_tensors: layer 0 assigned to device CPU, is_swa = 0");
        p.observe("load_tensors: layer 0 assigned to device Vulkan0, is_swa = 0");
        p.observe("tensor blk.0.ffn_up_exps.weight (128 MiB q2_K) buffer type overridden to CPU");
        assert_eq!(p.layers[&0], "Vulkan0");
        assert_eq!(p.overrides[&0], "CPU");
    }

    #[test]
    fn pairs_log_timings_by_task() {
        let mut engine = Engine::default();
        engine.observe("0.00 I slot print_timing: id  0 | task 622 | prompt eval time = 291.36 ms / 37 tokens ( 7.87 ms per token, 126.99 tokens per second)");
        engine.observe(
            "0.01 I slot print_timing: id  0 | task 622 | total time = 855.00 ms / 64 tokens",
        );
        assert_eq!(engine.requests[0].prefill, Some(126.99));
        assert_eq!(engine.requests[0].task, 622);
    }
}
