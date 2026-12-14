//! Legacy alternating histories and physical slots for continuous decoding.
use super::{Engine, ExpertKernel};

#[cfg(test)]
mod gpu_tests;

/// Short, opaque names suitable for JSON request history.
pub fn valid_session_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
}

#[derive(Default)]
pub(super) struct Cursor {
    pub id: Option<String>,
    pub prefix: Vec<u32>,
    pub drafting: bool,
    pub last_used: u64,
    experts: ExpertKernel,
    cpu_layers: usize,
}

impl Cursor {
    /// Both architectures have recurrent state. A checkpoint is usable only at the end
    /// of the entire saved prefix, with at least one prompt row left to run.
    pub fn matches(
        &self,
        ids: &[u32],
        drafting: bool,
        experts: ExpertKernel,
        cpu_layers: usize,
    ) -> bool {
        !self.prefix.is_empty()
            && (!drafting || self.drafting)
            && self.experts == experts
            && self.cpu_layers == cpu_layers
            && ids.len() > self.prefix.len()
            && ids.starts_with(&self.prefix)
    }

    pub fn begin(
        &mut self,
        ids: &[u32],
        cache: bool,
        drafting: bool,
        experts: ExpertKernel,
        cpu_layers: usize,
    ) -> usize {
        let reusable = cache && self.matches(ids, drafting, experts, cpu_layers);
        let cached = if reusable { self.prefix.len() } else { 0 };
        // A cancelled or failed request may have mutated its state. Only a
        // successful generation publishes the new prefix.
        self.prefix.clear();
        self.drafting = drafting;
        self.experts = experts;
        self.cpu_layers = cpu_layers;
        cached
    }
}

#[derive(Default)]
pub(super) struct Sessions {
    pub active: Cursor,
    pub other: Cursor,
    pub cursors: Vec<Cursor>,
    pub clock: u64,
}

impl Sessions {
    pub fn clear(&mut self) {
        self.active = Cursor::default();
        self.other = Cursor::default();
        for cursor in &mut self.cursors {
            *cursor = Cursor::default();
        }
    }

    pub fn drafting(&self, slot: usize, mask: u8) -> bool {
        if self.cursors.is_empty() {
            return self.active.drafting;
        }
        if mask == 0 {
            return self.cursors[slot].drafting;
        }
        self.cursors
            .iter()
            .enumerate()
            .any(|(i, c)| mask & (1 << i) != 0 && c.drafting)
    }

    /// A new name takes the vacant cursor or replaces the least recent one.
    /// The unnamed legacy chat participates in the same bounded cache.
    fn select(&mut self, id: Option<&str>) -> bool {
        if self.active.id.as_deref() == id {
            return false;
        }
        let switch = !self.active.prefix.is_empty()
            || (self.other.id.as_deref() == id && !self.other.prefix.is_empty());
        if switch {
            std::mem::swap(&mut self.active, &mut self.other);
        }
        if self.active.id.as_deref() != id {
            self.active = Cursor {
                id: id.map(str::to_owned),
                ..Default::default()
            };
        }
        switch
    }
}

impl Engine {
    /// Payload bytes reserved for all additional resident sequences, including
    /// verification journals. Driver allocation overhead is excluded.
    pub fn extra_session_bytes(&self) -> u64 {
        self.graph.session_buffers.as_ref().map_or(0, |pairs| {
            pairs
                .iter()
                .flat_map(|group| group.iter().skip(1))
                .map(|state| {
                    state.size() + self.graph.host_kv.get(state).map_or(0, wgpu::Buffer::size)
                })
                .sum()
        })
    }

    pub(super) fn begin_turn(
        &mut self,
        id: Option<&str>,
        ids: &[u32],
        cache: bool,
        drafting: bool,
    ) -> usize {
        if self.sessions.select(id) {
            self.activate_slot(self.graph.slot ^ 1);
        }
        self.sessions.active.begin(
            ids,
            cache,
            drafting,
            self.graph.expert_kernel,
            self.cpu_expert_layers,
        )
    }

    pub(super) fn activate_slot(&mut self, slot: usize) {
        if self.graph.slot == slot {
            return;
        }
        self.graph.slot = slot;
        for layer in &mut self.layers {
            layer.switch_session(&self.graph);
        }
        if let Some(drafter) = &mut self.drafter {
            drafter.switch_session(slot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_bounded() {
        assert!(valid_session_id("A.b-1_2"));
        assert!(valid_session_id(&"a".repeat(64)));
        for bad in ["", "a b", "x/y", "x\n", &"a".repeat(65)] {
            assert!(!valid_session_id(bad));
        }
    }

    #[test]
    fn replacement_and_cancellation_keep_the_other_cursor() {
        let mut s = Sessions::default();
        assert!(!s.select(Some("a")));
        s.active.prefix = vec![1];
        assert!(s.select(Some("b")));
        assert!(s.active.prefix.is_empty());
        s.active.prefix = vec![2];
        assert!(s.select(Some("a")));
        assert_eq!(s.active.prefix, [1]);
        assert!(s.select(Some("c")));
        assert!(s.active.prefix.is_empty());
        // An interrupted turn leaves its cursor vacant.
        assert!(!s.select(Some("b")));
        assert!(s.active.prefix.is_empty());
        assert!(s.select(Some("a")));
        assert_eq!(s.active.prefix, [1]);
        assert!(s.select(None));
        s.active.prefix = vec![9];
        assert!(s.select(Some("a")));
        assert!(s.select(None));
        assert_eq!(s.active.prefix, [9]);
    }

    #[test]
    fn compatibility_is_checked_per_turn() {
        let matched = |ids: &[u32], cache, draft, kernel, cpu| {
            let mut c = Cursor {
                prefix: vec![1, 2],
                ..Default::default()
            };
            let n = c.begin(ids, cache, draft, kernel, cpu);
            assert!(c.prefix.is_empty());
            n
        };
        let full = &[1, 2, 3];
        use ExpertKernel::{Matrix, Standard};
        assert_eq!(matched(full, true, false, Standard, 0), 2);
        assert_eq!(matched(&[1, 2], true, false, Standard, 0), 0);
        assert_eq!(matched(&[1, 3, 2], true, false, Standard, 0), 0);
        assert_eq!(matched(full, false, false, Standard, 0), 0);
        assert_eq!(matched(full, true, true, Standard, 0), 0);
        assert_eq!(matched(full, true, false, Matrix, 0), 0);
        assert_eq!(matched(full, true, false, Standard, 1), 0);
    }
}
