"""Tests for timing boundaries, identical prompts and basic workload checks."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from bench_cold import CASES, LENGTHS, basalt_response, check_answer, digest, messages, native_flags, rates, read_events, server_url


class ColdBenchTests(unittest.TestCase):
    def test_kernel_selection_and_draft_isolation(self):
        dense = ["--prefill-kernel", "f16"]
        experts = ["--expert-kernel", "matrix", "--overlap-transfers"]
        self.assertEqual(native_flags("standard", "native", "full"), [])
        self.assertEqual(native_flags("f16", "native", "full"), dense)
        self.assertEqual(native_flags("matrix", "native", "full"), dense + experts)
        both = ["--prefill-kernel", "matrix"] + experts
        self.assertEqual(native_flags("matrix-all", "native", "reduced"), both)
        flags = native_flags("matrix-all", "dflash", "reduced")
        self.assertEqual(flags[:len(both)], both)
        self.assertEqual(flags[flags.index("--draft-vocab") + 1], "reduced")
        self.assertEqual(flags[flags.index("--verify-window") + 1], "adaptive")

    def test_request_and_decode_clocks_are_distinct(self):
        result = rates(200, 101, 2.0, 2.5)
        self.assertEqual(result["prefill_tps"], 100)
        self.assertEqual(result["decode_tps"], 200)
        for args in [(200, 1, 1, 2), (200, 2, 1, 1), (0, 2, 1, 2)]:
            with self.assertRaises(ValueError):
                rates(*args)

    def test_stream_ignores_control_and_stop_events(self):
        ticks = iter([7.0, 7.5])
        events = [b': heartbeat', b'data: {"content": "", "tokens":[]}',
                  b'data: {"tokens":[1],"content":"A"}',
                  b'data: {"tokens":[2,3],"content":"BC"}',
                  b'data: {"tokens":[248046],"content":""}',
                  b'data: {"stop":true,"tokens":[4]}']
        result = read_events(events, 5.0, lambda: next(ticks))
        self.assertEqual(result[:4], ([1, 2, 3], "ABC", 2, 2.5))
        with self.assertRaises(ValueError):
            read_events(events[:-1], 0, lambda: 1)

    def test_basalt_counts_usage_and_skips_role_headers(self):
        ticks = iter([3.0, 5.0])
        events = [b'data: {"choices":[{"delta":{"role":"assistant"}}]}',
                  b'data: {"choices":[{"delta":{"content":"A"}}]}',
                  b'data: {"choices":[{"delta":{"content":"BC"}}]}',
                  b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3}}',
                  b'data: [DONE]']
        text, first, last, counts = basalt_response(events, 2.0, lambda: next(ticks))
        self.assertEqual((text, first, last, counts["completion_tokens"]), ("ABC", 1, 3, 3))
        with self.assertRaises(ValueError):
            basalt_response([b'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}'], 0)
        with self.assertRaises(ValueError):
            basalt_response(events[:3], 2, lambda: 4)

    def test_server_receives_resolved_loopback_port(self):
        command = ["server", "--port", "0"]
        with TemporaryDirectory() as folder, patch("bench_cold.subprocess.Popen") as start, \
                patch("bench_cold.urlopen") as get:
            start.return_value.poll.return_value = None
            get.return_value.__enter__.return_value.read.return_value = b'{"status":"ok"}'
            with server_url(command, SimpleNamespace(port=0, timeout=1), Path(folder) / "test") as url:
                port = int(start.call_args.args[0][-1])
                self.assertGreater(port, 0)
                self.assertEqual(url, f"http://127.0.0.1:{port}")
            start.return_value.terminate.assert_called_once()

    def test_lookup_position_changes_only_the_requested_key(self):
        for case in LENGTHS:
            original = messages(case)[0]["content"]
            rows = original.splitlines()[1:-1]
            middle, center_code = rows[len(rows) // 2].split()
            self.assertEqual(messages(case), messages(case, 50))
            for percent in (25, 75):
                key, code = rows[len(rows) * percent // 100].split()
                shifted = messages(case, percent)[0]["content"]
                self.assertEqual(shifted, original.replace(f"key {middle}.", f"key {key}."))
                self.assertTrue(check_answer(case, code, percent))
                self.assertFalse(check_answer(case, center_code, percent))
                self.assertFalse(check_answer(case, "x" * 80 + code, percent))
        self.assertEqual(messages("conversation"), messages("conversation", 75))

    def test_messages_and_checks(self):
        self.assertEqual(len(messages("conversation")), 3)
        self.assertFalse(check_answer("structured", "[]"))
        payload = json.dumps([dict(id=i, fruit="pear", crates=7) for i in range(1, 9)])
        self.assertTrue(check_answer("structured", "```json\n" + payload + "\n```"))
        for case in CASES:
            self.assertFalse(check_answer(case, ""))
            self.assertEqual(digest(messages(case)), digest(messages(case)))
        for case in LENGTHS:
            rows = messages(case)[0]["content"].splitlines()[1:-1]
            self.assertTrue(check_answer(case, rows[len(rows) // 2].split()[1]))
        self.assertNotEqual(digest([1, 2]), digest([2, 1]))
