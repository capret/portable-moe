"""Offline checks for Qwen4 KV precision comparisons."""
import unittest

from summarize_kv import CASES, MATCH, expected_bytes, summarize


def fixture(mode):
    return {
        (case, draft, trial): (("adapter", 4800), {
            **dict.fromkeys(MATCH, 0), "kv_bytes_per_session": expected_bytes(mode),
            "tokens": [1, 2], "eos": True, "prefill_ms": 10., "decode_per_second": 20.,
        })
        for case in CASES for draft in (0, 7) for trial in range(3)
    }


class KvTrials(unittest.TestCase):
    def test_payload_includes_scales_and_private_rings(self):
        self.assertEqual(expected_bytes("f32"), 356597760)
        self.assertEqual(expected_bytes("f16"), 178298880)
        self.assertEqual(expected_bytes("int8"), 99655680)
        candidate = fixture("int8")
        candidate[("log", 0, 0)][1]["kv_bytes_per_session"] -= 8192 * 640
        with self.assertRaisesRegex(ValueError, "KV payload"):
            list(summarize(fixture("f16"), candidate, ("f16", "int8")))

    def test_matches_require_tokens_and_stop_status(self):
        candidate = fixture("int8")
        candidate[("primes", 0, 0)][1]["eos"] = False
        candidate[("primes", 0, 1)][1]["tokens"] = [1, 3]
        rows = list(summarize(fixture("f16"), candidate, ("f16", "int8")))
        self.assertEqual(rows[0]["matching_outputs"], 1)
        self.assertEqual(rows[0]["int8_decode_tps"], 20.)
        self.assertEqual(rows[1]["matching_outputs"], 3)

    def test_different_slot_counts_rejected(self):
        candidate = fixture("f16")
        key = ("log", 7, 0)
        candidate[key] = (("adapter", 5120), candidate[key][1])
        with self.assertRaisesRegex(ValueError, "unmatched workload"):
            list(summarize(fixture("f32"), candidate))
