//! Allocate the shared target rows after seeing all speculative prefixes.
//! Only token IDs survive between steps. State advances on target output.
#[cfg(test)]
use super::BATCH;

#[derive(Clone, Copy)]
pub(super) enum Policy {
    Dynamic,
    // Exact pre-change behavior for interleaved hardware comparisons.
    #[cfg(test)]
    Fixed,
}

/// Round-robin by depth, starting at a different active slot each pass.
/// Every active slot gets its anchor before any receives speculative rows.
pub(super) fn split<const N: usize>(demand: [usize; N], step: u64, budget: usize) -> [usize; N] {
    let mut rows = [0; N];
    let active = demand.iter().filter(|&&v| v != 0).count();
    if active == 0 {
        return rows;
    }
    let start = demand
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0)
        .nth(step as usize % active)
        .unwrap()
        .0;
    debug_assert!(active <= budget);
    let mut remaining = budget.min(demand.iter().sum());
    while remaining > 0 {
        for k in 0..N {
            let i = (start + k) % N;
            if rows[i] < demand[i] {
                rows[i] += 1;
                remaining -= 1;
                if remaining == 0 {
                    break;
                }
            }
        }
    }
    rows
}

#[derive(Default)]
pub(super) struct Draft {
    pub ids: Vec<u32>,
}

impl Draft {
    /// The last prediction is the new anchor, even when every input guess
    /// matched. It must also match the proposal before later guesses can
    /// be used. It never counts as an extra accepted or committed row.
    pub fn advance(&mut self, predictions: &[u32]) {
        let n = predictions.len();
        if self.ids.len() > n && self.ids.starts_with(predictions) {
            self.ids.drain(..n);
        } else {
            self.ids.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn split<const N: usize>(demand: [usize; N], step: u64) -> [usize; N] {
        super::split(demand, step, BATCH)
    }

    #[test]
    fn wide_windows_preserve_anchor_and_journal_bounds() {
        assert_eq!(super::split([8; 8], 0, 16), [2; 8]);
        assert_eq!(super::split([8, 8], 0, 16), [8, 8]);
        for budget in 8..=16 {
            for step in 0..8 {
                let widths = [8, 0, 3, 2, 0, 8, 1, 6];
                let rows = super::split(widths, step, budget);
                assert_eq!(rows.iter().sum::<usize>(), budget);
                for (n, cap) in rows.into_iter().zip(widths) {
                    assert!(n <= cap && (n == 0) == (cap == 0));
                }
            }
        }
    }

    #[test]
    fn split_lends_all_unused_rows_and_never_starves_a_slot() {
        assert_eq!(split([8, 8], 0), [4, 4]);
        assert_eq!(split([1, 8], 0), [1, 7]);
        assert_eq!(split([8, 2], 0), [6, 2]);
        assert_eq!(split([8, 0], 0), [8, 0]);
        for a in 0..=BATCH {
            for b in 0..=BATCH {
                let [x, y] = split([a, b], 0);
                assert_eq!(x + y, (a + b).min(BATCH));
                assert!(x <= a && y <= b);
                assert!(x >= a.min(BATCH / 2) && y >= b.min(BATCH / 2));
                assert_eq!(split([b, a], 0), [y, x]);
            }
        }
    }

    #[test]
    fn spare_rows_rotate_across_sparse_slots() {
        let d = [8, 0, 0, 8, 0, 8, 0, 0];
        let mut totals = [0; 8];
        for step in 0..3 {
            let rows = split(d, step);
            assert_eq!(rows.iter().sum::<usize>(), 8);
            for (i, r) in rows.into_iter().enumerate() {
                totals[i] += r;
            }
        }
        assert_eq!(totals, d);
        assert_eq!(split([8; 8], 0), [1; 8]);
        assert_eq!(split([0, 1, 0, 6, 0, 0, 2, 0], 0), [0, 1, 0, 5, 0, 0, 2, 0]);
    }

    #[test]
    fn carry_only_after_verified_prefix_and_matching_bonus() {
        let fresh = || Draft {
            ids: (10..17).collect(),
        };
        for n in 1..=BATCH {
            let valid = (10..10 + n as u32).collect::<Vec<_>>();
            let mut draft = fresh();
            draft.advance(&valid);
            assert_eq!(draft.ids, (10 + n as u32..17).collect::<Vec<_>>());
            for mismatch in 0..n {
                let mut wrong = valid.clone();
                wrong[mismatch] = 248044;
                let mut draft = fresh();
                draft.advance(&wrong);
                assert!(draft.ids.is_empty());
            }
        }
    }
}
