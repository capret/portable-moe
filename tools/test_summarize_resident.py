"""The resident benchmark must exercise the requested path and preserve output IDs."""
import unittest

from summarize_resident import check_budget, check_native


class ResidentTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(cache_layout="resident", overlap_transfers=True, draft="7")
        self.stats = dict(interleaved_fills=3, prefill_gpu_fills=4, neural_draft=True,
                          proposed=7, tokens=[12, 34], cancelled=False)

    def test_greedy_and_draft_tokens_match(self):
        refs = {}
        first = check_native(self.config, "log", "resident", self.stats, refs)
        cfg = dict(cache_layout="profiled", overlap_transfers=False, draft="off")
        serial = dict(self.stats, proposed=0, interleaved_fills=0, neural_draft=False)
        self.assertEqual(first, check_native(cfg, "log", "profiled", serial, refs))
        with self.assertRaisesRegex(ValueError, "token replay"):
            check_native(cfg, "log", "profiled", dict(serial, tokens=[12, 35]), refs)

    def test_tiered_replay_compares_with_resident(self):
        refs = {}
        cfg = dict(self.config, cache_layout="tiered")
        first = check_native(self.config, "log", "resident", self.stats, refs)
        self.assertEqual(first, check_native(cfg, "log", "tiered", self.stats, refs))
        with self.assertRaisesRegex(ValueError, "unexpected settings"):
            check_native(cfg, "log", "resident", self.stats, refs)

    def test_memory_guards(self):
        cfg = dict(requested_slots="adaptive", max_running=1)
        plan = dict(adaptive=True, expert_host_mib=1, host_bank_bytes=0, stream_cache_bytes=1024, total_slots=4000)
        stats = dict(checks=4, stream_bytes=800, active_slots=3900, shrink_slots=120, restored_slots=20)
        check_budget(cfg, plan, stats)
        for key, value in [("stream_bytes", 1025), ("active_slots", 3901), ("checks", 0)]:
            with self.assertRaises(ValueError):
                check_budget(cfg, plan, dict(stats, **{key: value}))
        with self.assertRaisesRegex(ValueError, "host budget"):
            check_budget(cfg, dict(plan, host_bank_bytes=2**20), stats)

    def test_short_prompt_skips_overlap(self):
        short = dict(self.stats, interleaved_fills=0)
        check_native(self.config, "primes", "resident", short, {})
        with self.assertRaisesRegex(ValueError, "interleaved fills"):
            check_native(self.config, "log", "resident", short, {})
        with self.assertRaisesRegex(ValueError, "unexpected settings"):
            check_native(self.config, "log", "overlap", self.stats, {})

    def test_inactive_drafter_and_invalid_fills(self):
        with self.assertRaisesRegex(ValueError, "DFlash"):
            check_native(self.config, "log", "resident", dict(self.stats, proposed=0), {})
        with self.assertRaisesRegex(ValueError, "interleaved fills"):
            check_native(self.config, "log", "resident", dict(self.stats, prefill_gpu_fills=2), {})
