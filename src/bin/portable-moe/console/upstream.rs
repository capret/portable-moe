use std::{
    io::{BufRead, BufReader},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::super::CliResult;

#[derive(Clone)]
pub(super) struct Llama {
    url: String,
    client: ureq::Agent,
}

#[derive(Clone, Default, Serialize)]
pub(super) struct Status {
    pub model: Option<String>,
    pub meta: Value,
    pub slots: Vec<Value>,
    pub slot_count: Option<usize>,
    pub busy_slots: Option<usize>,
    pub prompt_total: Option<u64>,
    pub generated_total: Option<u64>,
    pub decode_rate: Option<f64>,
    pub prefill_rate: Option<f64>,
    pub queued: Option<u64>,
    pub cached: Option<u64>,
    pub prompt_seconds: Option<f64>,
    pub decode_seconds: Option<f64>,
    pub drafts: Option<u64>,
    pub accepted: Option<u64>,
    pub live_decode: Option<f64>,
    pub live_prefill: Option<f64>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct Timings {
    pub cache_n: Option<u64>,
    pub predicted_ms: Option<f64>,
    pub prompt_ms: Option<f64>,
    pub prompt_n: Option<u64>,
    pub predicted_n: Option<u64>,
    pub prompt_per_second: Option<f64>,
    pub predicted_per_second: Option<f64>,
}

impl Llama {
    pub fn new(port: u16) -> Self {
        Self {
            url: format!("http://127.0.0.1:{port}"),
            client: ureq::AgentBuilder::new()
                .redirects(0)
                .timeout_connect(Duration::from_secs(2))
                .timeout_read(Duration::from_secs(180))
                .build(),
        }
    }

    fn probe(&self, path: &str) -> Option<ureq::Response> {
        self.client
            .get(&format!("{}{path}", self.url))
            .timeout(Duration::from_secs(2))
            .call()
            .ok()
    }

    pub fn status(&self) -> Status {
        let models: Option<Value> = self.probe("/v1/models").and_then(|r| r.into_json().ok());
        let model = models
            .as_ref()
            .and_then(|v| v.pointer("/data/0/id")?.as_str().map(str::to_owned));
        if model.is_none() {
            return Status::default();
        }
        let slots: Option<Vec<Value>> = self.probe("/slots").and_then(|r| r.into_json().ok());
        let metrics = self
            .probe("/metrics")
            .and_then(|r| r.into_string().ok())
            .unwrap_or_default();
        Status {
            model,
            meta: models.and_then(|v| v.pointer("/data/0/meta").cloned()).unwrap_or_default(),
            slots: slots.iter().flatten().map(|s| json!({
                "id":s["id"],"task":s["id_task"],"ctx":s["n_ctx"], "busy":s["is_processing"],
                "tokens":s["n_prompt_tokens"],"processed":s["n_prompt_tokens_processed"],
                "cached":s["n_prompt_tokens_cache"], "speculative":s["speculative"],
                "decoded":s.pointer("/next_token/0/n_decoded").or_else(||s.pointer("/next_token/n_decoded"))
            })).collect(),
            slot_count: slots.as_ref().map(Vec::len),
            busy_slots: slots
                .as_ref()
                .and_then(|slots| {
                    slots
                        .iter()
                        .map(|s| s["is_processing"].as_bool())
                        .collect::<Option<Vec<_>>>()
                })
                .map(|busy| busy.into_iter().filter(|b| *b).count()),
            prompt_total: metric(&metrics, "llamacpp:prompt_tokens_total").map(|n| n as u64),
            generated_total: metric(&metrics, "llamacpp:tokens_predicted_total").map(|n| n as u64),
            decode_rate: average_rate(
                &metrics,
                "llamacpp:tokens_predicted_total",
                "llamacpp:tokens_predicted_seconds_total",
            ),
            prefill_rate: average_rate(
                &metrics,
                "llamacpp:prompt_tokens_total",
                "llamacpp:prompt_seconds_total",
            ),
            queued: metric(&metrics, "llamacpp:requests_deferred").map(|n| n as u64),
            cached: metric(&metrics, "llamacpp:prompt_tokens_cached_total").map(|n| n as u64),
            prompt_seconds: metric(&metrics, "llamacpp:prompt_seconds_total"),
            decode_seconds: metric(&metrics, "llamacpp:tokens_predicted_seconds_total"),
            drafts: metric(&metrics, "llamacpp:spec_decode_num_draft_tokens_total").map(|n| n as u64),
            accepted: metric(&metrics, "llamacpp:spec_decode_num_accepted_tokens_total").map(|n| n as u64),
            live_decode: metric(&metrics, "llamacpp:predicted_tokens_seconds"),
            live_prefill: metric(&metrics, "llamacpp:prompt_tokens_seconds"),
        }
    }

    pub fn generate(
        &self,
        body: Value,
        update: impl FnMut(&str, Option<Timings>) -> bool,
    ) -> CliResult<()> {
        let response = self
            .client
            .post(&format!("{}/v1/chat/completions", self.url))
            .send_json(body)
            .map_err(|e| match e {
                ureq::Error::Status(code, r) => format!(
                    "Model server returned {code}: {}",
                    r.into_string().unwrap_or_default()
                ),
                other => other.to_string(),
            })?;
        read_events(BufReader::new(response.into_reader()), update)
    }
}

fn read_events(
    reader: impl BufRead,
    mut update: impl FnMut(&str, Option<Timings>) -> bool,
) -> CliResult<()> {
    for line in reader.lines() {
        let line = line?;
        let Some(event) = line.strip_prefix("data:") else {
            continue;
        };
        if event.trim() == "[DONE]" {
            return Ok(());
        }
        let chunk: Value = serde_json::from_str(event)?;
        if let Some(err) = chunk.get("error") {
            return Err(format!("llama.cpp: {err}").into());
        }
        let content = chunk
            .pointer("/choices/0/delta/content")
            .and_then(Value::as_str)
            .unwrap_or("");
        let timings = chunk
            .get("timings")
            .filter(|v| v.is_object())
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?;
        if !update(content, timings) {
            break;
        }
    }
    Err("llama.cpp closed the stream before completion".into())
}

fn average_rate(metrics: &str, count: &str, time: &str) -> Option<f64> {
    let seconds = metric(metrics, time)?;
    if seconds <= 0.0 {
        return None;
    }
    Some(metric(metrics, count)? / seconds)
}

fn metric(metrics: &str, key: &str) -> Option<f64> {
    metrics.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        let name = fields.next()?.split('{').next()?;
        if name != key {
            return None;
        }
        let value: f64 = fields.next()?.parse().ok()?;
        (value.is_finite() && value >= 0.0).then_some(value)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_metrics_stay_unknown() {
        assert_eq!(
            metric("# TYPE x gauge\nx{backend=\"Vulkan\"} 73.25\n", "x"),
            Some(73.25)
        );
        assert_eq!(metric("x 2", "y"), None);
        assert_eq!(average_rate("n 12\ns 0.5", "n", "s"), Some(24.0));
        assert_eq!(average_rate("n 0\ns 0", "n", "s"), None);
    }
    #[test]
    fn streamed_text_and_backend_timings_can_arrive_separately() {
        let events = b"data: {\"choices\":[{\"delta\":{\"content\":\"42\"}}]}\n\ndata: {\"timings\":{\"predicted_n\":3,\"predicted_per_second\":42.5}}\n\ndata: [DONE]\n";
        let mut text = String::new();
        let mut timings = None;
        read_events(events.as_slice(), |delta, t| {
            text.push_str(delta);
            if t.is_some() {
                timings = t;
            }
            true
        })
        .unwrap();
        assert_eq!(text, "42");
        assert_eq!(timings.unwrap().predicted_n, Some(3));
        assert!(read_events(b"data: {}\n".as_slice(), |_, _| true).is_err());
    }
}
