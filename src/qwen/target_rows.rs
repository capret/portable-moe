//! Tune the shared target pass independently from per-request drafting.
//! Compare elapsed time per committed row with the same set of ready slots.
use super::device::{BATCH, TARGET_ROWS};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TargetRows {
    Auto,
    #[serde(untagged)]
    Fixed(usize),
}

impl Default for TargetRows {
    fn default() -> Self {
        Self::Fixed(BATCH)
    }
}

impl std::str::FromStr for TargetRows {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> anyhow::Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            _ => match value.parse::<usize>() {
                Ok(n @ BATCH..=TARGET_ROWS) => Ok(Self::Fixed(n)),
                _ => anyhow::bail!("expected --target-rows auto or {BATCH}..{TARGET_ROWS}"),
            },
        }
    }
}

#[derive(Default, Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum RowPhase {
    #[default]
    Idle,
    Baseline,
    Probe,
    Wide,
    Cooldown,
}

#[derive(Default, Debug, Clone, Copy, Serialize)]
pub struct AutoRowStats {
    /// Last decision. Timings are totals divided by advances across all slots.
    pub phase: RowPhase,
    pub ready: usize,
    pub acceptance: Option<f64>,
    pub baseline_ms_per_token: Option<f64>,
    pub wide_ms_per_token: Option<f64>,
    /// Cumulative since enabling Auto, including previous batches.
    pub probes: u64,
    pub promotions: u64,
    pub fallbacks: u64,
    pub transfer_stops: u64,
    pub baseline_bytes_per_token: Option<f64>,
    /// Display only. Never used for decisions about a new set of requests.
    pub last_trial: Option<RowTrial>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct RowTrial {
    pub ready: usize,
    pub baseline_ms_per_token: f64,
    pub wide_ms_per_token: f64,
    pub acceptance: Option<f64>,
    pub kept: bool,
    pub baseline_bytes_per_token: f64,
    pub wide_bytes_per_token: f64,
    pub transfer_stop: bool,
}

#[derive(Default)]
struct Sample {
    passes: usize,
    bytes: u64,
    ms: f64,
    proposed: usize,
    accepted: usize,
    wide: usize,
}

impl Sample {
    fn cost(&self, ready: usize) -> f64 {
        self.ms / (self.passes * ready + self.accepted) as f64
    }
    fn traffic(&self, ready: usize) -> f64 {
        self.bytes as f64 / (self.passes * ready + self.accepted) as f64
    }
    fn acceptance(&self) -> Option<f64> {
        (self.proposed != 0).then(|| self.accepted as f64 / self.proposed as f64)
    }
}

// Avoid oscillating near a tie. A wide pass has to win by 2% to stay on,
// but a single slightly slower block does not immediately switch it off.
const ENTER: f64 = 0.98;
const EXIT: f64 = 1.04;
const RETRY_AFTER: usize = 48;
const RECALIBRATE_AFTER: usize = 32;

#[derive(Default)]
pub(super) struct RowController {
    pub stats: AutoRowStats,
    slots: (u8, u8),
    phase: RowPhase,
    sample: Sample,
    remaining: usize,
}

impl RowController {
    // A new turn may replace an old one at exactly the same physical index.
    pub fn reset_batch(&mut self) {
        let AutoRowStats {
            probes,
            promotions,
            fallbacks,
            transfer_stops,
            last_trial,
            ..
        } = self.stats;
        *self = Self {
            stats: AutoRowStats {
                probes,
                promotions,
                fallbacks,
                transfer_stops,
                last_trial,
                ..Default::default()
            },
            ..Default::default()
        };
    }

    pub fn choose(&mut self, widths: &[usize; BATCH], capacity: usize, remaining: usize) -> usize {
        use RowPhase::*;
        let mut slots = (0, 0);
        for (i, &width) in widths.iter().enumerate() {
            slots.0 |= u8::from(width > 0) << i;
            slots.1 |= u8::from(width > 1) << i;
        }
        if self.slots != slots {
            self.reset_batch();
            self.slots = slots;
        }
        let ready = slots.0.count_ones() as usize;
        self.stats.ready = ready;
        if capacity <= BATCH || ready < 2 || widths.iter().sum::<usize>() <= BATCH {
            self.phase = Idle;
            self.sample = Sample::default();
        } else if self.phase == Idle {
            self.phase = Baseline;
        }
        // Avoid starting an experiment when a short reply is about to end.
        // Calibrated Auto still probes 16. Larger manual windows do not
        // silently change existing policies or the cost baseline.
        let probe = capacity.min(2 * BATCH);
        if self.phase == Probe && self.sample.passes == 0 {
            if remaining < probe {
                self.phase = Baseline;
            } else {
                self.stats.probes += 1;
            }
        }
        self.stats.phase = self.phase;
        if matches!(self.phase, Probe | Wide) {
            probe
        } else {
            BATCH
        }
    }

    pub fn observe(&mut self, rows: usize, accepted: usize, ms: f64, uploaded_bytes: u64) {
        use RowPhase::*;
        let ready = self.stats.ready;
        if self.phase == Idle || !ms.is_finite() || ms <= 0. {
            return;
        }
        if self.phase == Cooldown {
            self.remaining -= 1;
            if self.remaining == 0 {
                self.phase = Baseline;
            }
            return;
        }
        debug_assert!(rows >= ready + accepted);
        let s = &mut self.sample;
        s.passes += 1;
        s.ms += ms;
        s.bytes += uploaded_bytes;
        s.proposed += rows - ready;
        s.accepted += accepted;
        s.wide += usize::from(rows > BATCH);
        // Measure a block rather than a single step: saved draft suffixes
        // are cheaper than the forward that paid for the next few passes.
        let passes = if self.phase == Baseline {
            ready
        } else {
            ready.div_ceil(2).max(2)
        };
        let early_loss =
            self.phase != Baseline && s.passes >= 2 && s.acceptance().is_some_and(|a| a < 0.55);
        // Avoid paying for the rest of an already losing wide probe when
        // it also needs more expert traffic per committed token. Do not
        // penalize higher traffic if elapsed time is competitive.
        let transfer_stop = self.phase == Probe
            && s.passes >= 2
            && s.passes < passes
            && !early_loss
            && s.wide > 0
            && self
                .stats
                .baseline_bytes_per_token
                .is_some_and(|v| s.traffic(ready) > v)
            && self
                .stats
                .baseline_ms_per_token
                .is_some_and(|v| s.cost(ready) > EXIT * v);
        if transfer_stop {
            self.stats.transfer_stops += 1;
        }
        if s.passes < passes && !early_loss && !transfer_stop {
            return;
        }
        let s = std::mem::take(&mut self.sample);
        let cost = s.cost(ready);
        self.stats.acceptance = s.acceptance();
        if self.phase == Baseline {
            self.stats.baseline_ms_per_token = Some(cost);
            self.stats.baseline_bytes_per_token = Some(s.traffic(ready));
            // At full occupancy every narrow row is an anchor. Only a probe
            // can give an acceptance signal in that case.
            if ready == BATCH || s.acceptance().is_some_and(|a| a >= 0.80) {
                self.phase = Probe;
            }
            return;
        }
        self.stats.wide_ms_per_token = Some(cost);
        let baseline = self
            .stats
            .baseline_ms_per_token
            .expect("measured before probing");
        let limit = if self.phase == Probe { ENTER } else { EXIT };
        let keep =
            s.wide > 0 && s.acceptance().is_some_and(|a| a >= 0.65) && cost < limit * baseline;
        if self.phase == Probe {
            self.stats.last_trial = Some(RowTrial {
                ready,
                baseline_ms_per_token: baseline,
                wide_ms_per_token: cost,
                acceptance: s.acceptance(),
                kept: keep,
                baseline_bytes_per_token: self.stats.baseline_bytes_per_token.unwrap_or_default(),
                wide_bytes_per_token: s.traffic(ready),
                transfer_stop,
            });
        }
        if !keep {
            self.stats.fallbacks += 1;
            self.phase = Cooldown;
            self.remaining = RETRY_AFTER;
        } else if self.phase == Probe {
            self.stats.promotions += 1;
            self.phase = Wide;
            self.remaining = RECALIBRATE_AFTER;
        } else {
            self.remaining = self.remaining.saturating_sub(s.passes);
            if self.remaining == 0 {
                self.phase = Baseline;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAIR: [usize; 8] = [8, 8, 0, 0, 0, 0, 0, 0];

    fn sample(c: &mut RowController, widths: [usize; 8], budget: usize, accepted: usize, ms: f64) {
        assert_eq!(c.choose(&widths, 16, 128), budget);
        c.observe(budget, accepted, ms, 0);
    }

    #[test]
    fn transfer_pressure_stops_only_slow_probes() {
        for (ms, bytes, stop) in [(20., 320, true), (15., 320, false), (20., 160, false)] {
            let mut c = RowController::default();
            for _ in 0..8 {
                assert_eq!(c.choose(&[8; 8], 32, 128), 8);
                c.observe(8, 0, 8., 80);
            }
            for _ in 0..2 {
                assert_eq!(c.choose(&[8; 8], 32, 128), 16);
                c.observe(16, 8, ms, bytes);
            }
            assert_eq!(c.stats.transfer_stops, u64::from(stop));
            if stop {
                let trial = c.stats.last_trial.unwrap();
                assert!(trial.transfer_stop && !trial.kept);
                assert_eq!(
                    (trial.baseline_bytes_per_token, trial.wide_bytes_per_token),
                    (10., 20.)
                );
                assert_eq!(c.choose(&[8; 8], 32, 128), 8);
            } else {
                assert_eq!(c.choose(&[8; 8], 32, 128), 16);
            }
        }
    }

    #[test]
    fn wire_format_and_bounds() {
        assert_eq!(TargetRows::default(), TargetRows::Fixed(8));
        for value in ["auto", "8", "12", "16", "24", "32"] {
            let policy = value.parse::<TargetRows>().unwrap();
            let encoded = serde_json::to_string(&policy).unwrap();
            assert_eq!(encoded.trim_matches('"'), value);
            assert_eq!(
                serde_json::from_str::<TargetRows>(&encoded).unwrap(),
                policy
            );
        }
        for bad in ["7", "33", "12.5", "16x", "true", ""] {
            assert!(bad.parse::<TargetRows>().is_err());
        }
    }

    #[test]
    fn compares_cost_per_advance_and_exits_on_poor_acceptance() {
        let mut c = RowController::default();
        for _ in 0..2 {
            sample(&mut c, PAIR, 8, 6, 8.0);
        }
        for _ in 0..2 {
            sample(&mut c, PAIR, 16, 14, 14.0);
        }
        assert_eq!(c.stats.baseline_ms_per_token, Some(1.));
        assert_eq!(c.stats.wide_ms_per_token, Some(0.875));
        assert_eq!(c.stats.promotions, 1);
        for _ in 0..2 {
            sample(&mut c, PAIR, 16, 3, 4.0);
        }
        assert_eq!(c.stats.fallbacks, 1);
        for _ in 0..RETRY_AFTER + 2 {
            sample(&mut c, PAIR, 8, 6, 8.0);
        }
        assert_eq!(c.choose(&PAIR, 16, 128), 16);
        assert_eq!(c.stats.probes, 2);
    }

    #[test]
    fn a_full_batch_probes_and_rejects_a_slow_wide_window() {
        let mut c = RowController::default();
        for _ in 0..8 {
            sample(&mut c, [8; 8], 8, 0, 8.);
        }
        for _ in 0..4 {
            sample(&mut c, [8; 8], 16, 8, 17.);
        }
        assert_eq!(c.choose(&[8; 8], 16, 128), 8);
        assert_eq!(c.stats.phase, RowPhase::Cooldown);
        assert_eq!(c.stats.fallbacks, 1);
        assert_eq!(c.stats.promotions, 0);
    }

    #[test]
    fn avoids_unproductive_or_unsupported_trials() {
        let mut c = RowController::default();
        for _ in 0..16 {
            sample(&mut c, PAIR, 8, 2, 4.);
        }
        for _ in 0..2 {
            sample(&mut c, PAIR, 8, 6, 4.);
        }
        assert_eq!(c.choose(&PAIR, 16, 15), 8);
        for widths in [
            [8, 0, 0, 0, 0, 0, 0, 0],
            [1; 8],
            [0; 8],
            [4, 4, 0, 0, 0, 0, 0, 0],
        ] {
            assert_eq!(c.choose(&widths, 16, 128), 8);
            assert_eq!(c.stats.phase, RowPhase::Idle);
        }
        for _ in 0..16 {
            assert_eq!(c.choose(&PAIR, 8, 128), 8);
            c.observe(8, 6, 4., 0);
        }
        assert_eq!(c.stats.probes, 0);
    }

    #[test]
    fn refreshes_a_successful_measurement_and_keeps_its_summary() {
        let mut c = RowController::default();
        for _ in 0..2 {
            sample(&mut c, PAIR, 8, 6, 8.);
        }
        for _ in 0..2 {
            sample(&mut c, PAIR, 16, 14, 14.);
        }
        for _ in 0..RECALIBRATE_AFTER {
            sample(&mut c, PAIR, 16, 14, 16.2);
        }
        assert_eq!(c.choose(&PAIR, 16, 128), 8);
        assert_eq!(c.stats.phase, RowPhase::Baseline);
        c.reset_batch();
        let trial = c.stats.last_trial.unwrap();
        assert!(trial.kept);
        assert_eq!(trial.baseline_ms_per_token, 1.);
        assert_eq!(trial.wide_ms_per_token, 0.875);
        assert_eq!(c.stats.baseline_ms_per_token, None);
    }

    #[test]
    fn invalidates_costs_on_changes_of_slots_or_drafting() {
        for next in [[8, 0, 8, 0, 0, 0, 0, 0], [8, 1, 0, 0, 0, 0, 0, 0], PAIR] {
            let mut c = RowController::default();
            for _ in 0..2 {
                sample(&mut c, PAIR, 8, 6, 8.);
            }
            sample(&mut c, PAIR, 16, 14, 10.);
            if next == PAIR {
                c.reset_batch();
            }
            assert_eq!(c.choose(&next, 16, 128), 8);
            assert_eq!(c.stats.probes, 1);
            assert_eq!(c.stats.baseline_ms_per_token, None);
        }
    }
}
