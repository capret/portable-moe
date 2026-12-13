import unittest

from bench_cold import CASES, LENGTHS, digest, messages, rates
from summarize_cold import validate


class ColdSummaryTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for case in CASES:
            n = LENGTHS.get(case, 100)
            for engine in ["native", "llama", "basalt"]:
                row = dict(case=case, engine=engine, context=n + 512, kv="int8",
                           messages_sha256=digest(messages(case)), prompt=n, output=100,
                           **rates(n, 100, 2.0, 4.0), check="True",
                           prompt_sha256="" if engine == "basalt" else "shared")
                self.rows.append(row)

    def test_failed_checks_remain_visible(self):
        self.rows[0]["check"] = "False"
        self.assertEqual(validate(self.rows[::-1]), self.rows)

    def test_duplicate_missing_and_mismatched_trials(self):
        for rows in [self.rows + self.rows[:1], self.rows[:-1], []]:
            with self.assertRaises(ValueError):
                validate(rows)
        for field, value in [("prompt_sha256", "mismatch"), ("messages_sha256", "mismatch"),
                             ("context", 2048), ("decode_tps", 11.0), ("prefill_tps", float("nan"))]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate([{**self.rows[0], field: value}] + self.rows[1:])
