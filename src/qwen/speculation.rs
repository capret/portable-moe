//! Per-request speculation control. The decision only selects which
//! candidates to verify. It never changes the target's token selection.
use super::BATCH;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Retain numeric lengths on the wire, with "auto" for neural adaptation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DraftMode {
    Auto,
    #[serde(untagged)]
    Fixed(usize),
}

impl From<usize> for DraftMode {
    fn from(length: usize) -> Self {
        Self::Fixed(length)
    }
}

impl std::str::FromStr for DraftMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        if s == "auto" {
            return Ok(Self::Auto);
        }
        match s.parse::<usize>() {
            Ok(v) if v < BATCH => Ok(Self::Fixed(v)),
            _ => anyhow::bail!("expected --draft auto or 0..7"),
        }
    }
}

impl DraftMode {
    pub fn max_tokens(self, has_dflash: bool) -> Result<usize> {
        match self {
            Self::Auto => {
                ensure!(has_dflash, "automatic drafting requires DFlash 2");
                Ok(BATCH - 1)
            }
            Self::Fixed(n) => {
                ensure!(n < BATCH, "draft must be smaller than {BATCH}");
                Ok(n)
            }
        }
    }
}

/// Limits the DFlash prefix sent to the target. Independent of Auto's
/// choice between invoking the drafter and taking a greedy step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VerifyWindow {
    #[default]
    Full,
    Adaptive,
}

impl std::str::FromStr for VerifyWindow {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "full" => Ok(Self::Full),
            "adaptive" => Ok(Self::Adaptive),
            _ => anyhow::bail!("expected --verify-window full|adaptive"),
        }
    }
}

impl VerifyWindow {
    /// The slice already excludes stop tokens and positions past the request
    /// limit. A four-row projection tile fits the anchor and three guesses.
    pub(super) fn prefix(self, confidence: &[f32]) -> usize {
        const SHORT: usize = 3;
        const MIN_GAIN: f32 = 0.55;
        const EXTRA_COST: f32 = 0.09;
        let n = confidence.len();
        if self == Self::Full || n < SHORT {
            return n;
        }
        // Later guesses only count when all preceding guesses match.
        // Approximate expected advances by summing prefix masses, including
        // the target's guaranteed advance. These weights are heuristics.
        let mut mass = 1.;
        let mut gain = 0.;
        for &score in &confidence[..SHORT] {
            mass *= score;
            gain += mass;
        }
        if gain < MIN_GAIN {
            return 0;
        }
        let mut extra = 0.;
        for &score in &confidence[SHORT..] {
            mass *= score;
            extra += mass;
        }
        if extra < (1. + gain) * EXTRA_COST * (n - SHORT) as f32 {
            SHORT
        } else {
            n
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Default)]
pub struct AutoDraftStats {
    /// Single-token target advances, excluding the first prediction from prefill.
    pub greedy_steps: usize,
    /// Target steps using a neural draft, including retained suffixes and
    /// proposals beginning with EOS. Report::draft_calls counts forwards.
    pub draft_batches: usize,
    pub fallbacks: usize,
    pub retries: usize,
    /// Last completed step. None during prefill.
    pub last_drafted: Option<bool>,
    /// Milliseconds per committed advance. Draft cost includes verification.
    pub greedy_ms_per_token: Option<f64>,
    pub draft_ms_per_token: Option<f64>,
}

const CALIBRATION: usize = 3;
// Smooth over a short run of rejected proposals inside a productive
// sequence. A new sequence can still exit after just two expensive misses.
const WINDOW: usize = 8;
const INITIAL_PAUSE: usize = 32;
const MAX_PAUSE: usize = 128;

/// Always maintain the draft KV while paused so a retry needs no prompt replay.
#[derive(Default)]
pub(super) struct Controller {
    pub stats: AutoDraftStats,
    greedy: [f64; 5],
    // Sum elapsed time and advances separately, so a batch accepting all
    // seven proposals has the correct weight against one accepting none.
    recent: [(f64, usize); WINDOW],
    samples: usize,
    pause: usize,
    backoff: usize,
}

impl Controller {
    pub fn should_draft(&self, available: usize) -> bool {
        // Short tails seldom amortize a full eight-position neural forward.
        available >= 3 && self.stats.greedy_steps >= CALIBRATION && self.pause == 0
    }

    pub fn observe_greedy(&mut self, ms: f64) {
        self.greedy[self.stats.greedy_steps % self.greedy.len()] = ms;
        self.stats.greedy_steps += 1;
        self.stats.last_drafted = Some(false);
        self.pause = self.pause.saturating_sub(1);
        let mut sorted = self.greedy;
        let len = sorted.len().min(self.stats.greedy_steps);
        sorted[..len].sort_unstable_by(f64::total_cmp);
        self.stats.greedy_ms_per_token = Some(sorted[len / 2]);
    }

    pub fn observe_draft(&mut self, ms: f64, accepted: usize) {
        let retry = self.samples == 0 && self.stats.fallbacks > 0;
        self.stats.retries += usize::from(retry);
        self.stats.draft_batches += 1;
        self.stats.last_drafted = Some(true);
        self.recent[self.samples % WINDOW] = (ms, 1 + accepted);
        self.samples += 1;
        let window = &self.recent[..self.samples.min(WINDOW)];
        let elapsed = window.iter().map(|v| v.0).sum::<f64>();
        let advances = window.iter().map(|v| v.1).sum::<usize>();
        let cost = elapsed / advances as f64;
        self.stats.draft_ms_per_token = Some(cost);
        let baseline = self
            .stats
            .greedy_ms_per_token
            .expect("calibrated before drafting");
        // A single miss should not turn off an otherwise profitable run.
        // A retry needs a clearer win to leave greedy decoding.
        let stop = if retry {
            cost >= baseline * 0.90
        } else {
            (self.samples >= 3 && cost >= baseline * 0.95)
                || (self.samples == 2 && cost >= baseline * 1.50)
        };
        if stop {
            self.backoff = (2 * self.backoff).clamp(INITIAL_PAUSE, MAX_PAUSE);
            self.pause = self.backoff;
            self.samples = 0;
            self.stats.fallbacks += 1;
        } else if self.samples >= WINDOW {
            self.backoff = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_keeps_a_bounded_prefix() {
        let adaptive = VerifyWindow::Adaptive;
        for n in 0..BATCH {
            assert_eq!(VerifyWindow::Full.prefix(&[0.1; BATCH][..n]), n);
            assert_eq!(adaptive.prefix(&[1.; BATCH][..n]), n);
            assert!(adaptive.prefix(&[0.2; BATCH][..n]) <= n);
        }
        assert_eq!(adaptive.prefix(&[0.1; 7]), 0);
        assert_eq!(adaptive.prefix(&[1., 1., 1., 0.1, 1., 1., 1.]), 3);
        assert_eq!(adaptive.prefix(&[0.1, 0.1]), 2);
        assert_eq!(adaptive.prefix(&[0.99; 7]), 7);
        assert_eq!(VerifyWindow::default(), VerifyWindow::Full);
        assert_eq!("adaptive".parse::<VerifyWindow>().unwrap(), adaptive);
        assert_eq!(serde_json::to_string(&adaptive).unwrap(), r#""adaptive""#);
        assert!("short".parse::<VerifyWindow>().is_err());
    }

    #[test]
    fn draft_options_preserve_numeric_api() {
        for (json, mode) in [
            ("0", DraftMode::Fixed(0)),
            ("7", DraftMode::Fixed(7)),
            (r#""auto""#, DraftMode::Auto),
        ] {
            assert_eq!(serde_json::from_str::<DraftMode>(json).unwrap(), mode);
            assert_eq!(serde_json::to_string(&mode).unwrap(), json);
        }
        assert!(DraftMode::Auto.max_tokens(false).is_err());
        assert!(DraftMode::Fixed(8).max_tokens(true).is_err());
        assert_eq!(
            "auto"
                .parse::<DraftMode>()
                .unwrap()
                .max_tokens(true)
                .unwrap(),
            7
        );
        assert!("8".parse::<DraftMode>().is_err());
        assert!(serde_json::from_str::<DraftMode>(r#""unknown""#).is_err());
    }

    fn calibrated() -> Controller {
        let mut c = Controller::default();
        for ms in [100., 10., 10.] {
            assert!(!c.should_draft(7));
            c.observe_greedy(ms);
        }
        assert_eq!(c.stats.greedy_ms_per_token, Some(10.));
        assert!(c.should_draft(7));
        assert!(!c.should_draft(2));
        c
    }

    #[test]
    fn cost_is_weighted_by_progress_and_forgets_old_batches() {
        let mut c = calibrated();
        for accepted in [7, 0, 6, 2] {
            c.observe_draft(30., accepted);
            assert!(c.should_draft(7));
        }
        assert_eq!(c.stats.draft_ms_per_token, Some(120. / 19.));
        for accepted in [3, 1, 1, 0] {
            c.observe_draft(30., accepted);
            assert!(c.should_draft(7));
        }
        c.observe_draft(30., 0);
        assert!(!c.should_draft(7));
        assert_eq!(c.stats.fallbacks, 1);
    }

    #[test]
    fn retries_back_off_and_recover() {
        let mut c = calibrated();
        for _ in 0..2 {
            c.observe_draft(40., 0);
        }
        for n in [32, 64, 128, 128] {
            for _ in 0..n {
                assert!(!c.should_draft(7));
                c.observe_greedy(10.);
            }
            assert!(c.should_draft(7));
            if c.stats.retries < 3 {
                c.observe_draft(29., 2);
            }
        }
        for _ in 0..WINDOW {
            c.observe_draft(30., 6);
        }
        assert!(c.should_draft(7));
        assert_eq!(c.stats.retries, 4);
        assert_eq!(c.stats.fallbacks, 4);
        assert_eq!(c.backoff, 0);
    }
}
