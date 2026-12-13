import json
import unittest

from summarize_target_rows import CASES, POLICIES, read_trials, summarize


def trials():
    for task, n, vocab in CASES:
        for rows, rate in zip(POLICIES, (100, 115, 110)):
            for i in range(4):
                tps = rate + i - 2 if i else 500
                yield dict(workload=task, slots=n, vocab=vocab, trial=i, rows=rows,
                           ms=64000 / tps, tokens=64, tokens_per_second=tps,
                           adaptive=dict(probes=1, promotions=1, fallbacks=0)
                           if rows == "auto" else None)


class TargetRowTests(unittest.TestCase):
    def test_warmups_and_log_prefixes(self):
        lines = ["wide adapter test"] + ["wide " + json.dumps(r) for r in trials()]
        rows = list(summarize(read_trials(lines)))
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0][3:], (100, 115, 110, 10, 3, 3, 0))

    def test_incomplete_duplicate_or_unmatched(self):
        runs = list(trials())
        first = runs[0]
        for invalid in (runs[1:], runs + [first],
                        [dict(first, tokens=32, ms=first["ms"] / 2)] + runs[1:],
                        [dict(first, ms=0)] + runs[1:]):
            with self.assertRaises(ValueError):
                read_trials(map(json.dumps, invalid))
