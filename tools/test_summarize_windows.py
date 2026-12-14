"""Offline checks for Qwen4 command recording trial counters."""
import unittest

from summarize_windows import check_blocks, check_kernels, check_recording, dispatch_savings, load_trials


class RecordingTrials(unittest.TestCase):
    counts = (7, 0, 0, 38, 0, 0, 0, 4)

    def test_dispatch_savings(self):
        self.assertEqual(dispatch_savings({"subgroups": True}, 2, True), 320)
        for subgroups in (True, False):
            for fused in (True, False):
                enabled = fused and subgroups
                row = dict(subgroups=subgroups, projection_fusion=enabled)
                expected = (600 if enabled else 320) if fused else 0
                self.assertEqual(dispatch_savings(row, 2, fused), expected)
                with self.assertRaisesRegex(ValueError, "projection fusion"):
                    dispatch_savings(dict(row, projection_fusion=not enabled), 2, fused)

    def test_packed_precision_path(self):
        fixed = dict(ahead=True, rank=True, moves=False, greedy=True,
                     compare_packed=True, hyper=True, dense=True, subgroups=False,
                     report={"draft_ms": 1.2})
        for variant in ("original", "combined"):
            row = dict(fixed, variant=variant, packed_q8=variant == "combined")
            self.assertEqual(check_blocks(row, "log")["packed_q8"], row["packed_q8"])
            for flag in ("rank", "moves", "greedy", "ahead", "hyper", "dense", "packed_q8"):
                with self.subTest(variant=variant, flag=flag), self.assertRaises(ValueError):
                    check_blocks({**row, flag: not row[flag]}, "log")
        with self.assertRaises(ValueError):
            load_trials(None, None, 1, True, packed=True)
        with self.assertRaises(ValueError):
            load_trials(None, None, 1, False, blocks=True, packed=True)

    def test_projection_isolation(self):
        fixed = dict(ahead=True, rank=True, moves=False, greedy=True,
                     subgroups=True, report={"draft_ms": 2.4})
        for variant in ("original", "combined", "hyper", "dense"):
            row = dict(fixed, variant=variant, hyper=variant in ("combined", "hyper"),
                       dense=variant in ("combined", "dense"))
            check_blocks(row, "primes")
            for flag in ("rank", "moves", "greedy", "ahead", "hyper", "dense"):
                with self.subTest(variant=variant, flag=flag), self.assertRaises(ValueError):
                    check_blocks({**row, flag: not row[flag]}, "primes")

    def test_kernel_isolation(self):
        selected = dict(variant="selected", ahead=True, rank=True, moves=False, greedy=True)
        check_kernels(selected, "log")
        with self.assertRaises(ValueError):
            check_kernels({**selected, "moves": True}, "log")
        for variant in ("original", "rank", "moves", "greedy", "combined"):
            row = {"variant": variant, "ahead": True}
            row.update({name: variant == name or variant == "combined"
                        for name in ("rank", "moves", "greedy")})
            check_kernels(row, "log")
            for flag in ("rank", "moves", "greedy", "ahead"):
                with self.subTest(variant=variant, flag=flag), self.assertRaises(ValueError):
                    check_kernels({**row, flag: not row[flag]}, "log")

    def trial(self, *, prepared=49, hits=46, commits=0, slots=143, layers=40,
              timers=False, inline=False):
        row = {
            "variant": "combined", "ahead": True, "compare_inline": inline,
            "inline": inline, "wall_ms": 12, "gpu_layers": layers, "slots": slots,
            "report": {"cache_layout": "profiled", "decode_ms": 10,
                       "prepared_buffers": prepared, "recorded_ahead": hits,
                       "prepare_ms": 1 if prepared else 0, "inline_commits": commits},
        }
        return check_recording(row, self.counts, timers, 11, "log")

    def test_one_cold_recording_per_width(self):
        self.assertEqual(self.trial()["recorded_ahead"], 46)
        self.assertEqual(self.trial(slots=64, prepared=45, hits=43)["recorded_ahead"], 43)
        for invalid in (dict(hits=48), dict(prepared=48), dict(slots=64),
                        dict(layers=39), dict(timers=True)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.trial(**invalid)

    def test_fallbacks_and_journal(self):
        self.trial(prepared=0, hits=0, timers=True)
        self.trial(prepared=0, hits=0, layers=39)
        self.trial(inline=True, commits=42)
        with self.assertRaises(ValueError):
            self.trial(inline=True, commits=49)
        with self.assertRaises(ValueError):
            self.trial(commits=42)
