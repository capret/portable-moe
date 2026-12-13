"""Offline checks for budget fitting and paired expert traffic accounting."""
import json
import tempfile
import unittest
from pathlib import Path

from fit_cache import CAPS, LAYERS, SLOTS, TRAIN, fit
from summarize_layout import EXPERT_BYTES, trials


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.old = dict.fromkeys(range(LAYERS), SLOTS)
        curve = {(i, n): abs(144 - n) for i in range(LAYERS) for n in CAPS}
        self.curves = {(c, d): curve for c in TRAIN for d in (7, 0)}
        self.plan = fit(self.curves, self.old)

    def test_budget_and_holdout(self):
        self.assertEqual(sum(self.plan), LAYERS * SLOTS)
        self.assertTrue(all(n in CAPS[1:-1] for n in self.plan))
        # A held-out workload with a very different optimum cannot affect the fit.
        self.curves["unseen", 7] = {(i, n): n*i*100 for i in range(LAYERS) for n in CAPS}
        self.assertEqual(fit(self.curves, self.old), self.plan)

    def test_reject_changed_inputs_and_transfer_counts(self):
        records = []
        for (case, draft), curve in self.curves.items():
            for variant, plan in (("previous", tuple(self.old.values())), ("tuned", self.plan)):
                n = sum(curve[i, cap] for i, cap in enumerate(plan)) if variant == "tuned" else 50
                report = dict(cache_layout="profiled", cache_policy="adaptive", prefill_kernel="f16",
                              expert_kernel="matrix", verify_window="adaptive", draft_vocab="full",
                              cached=0, cancelled=False, short_windows=True, neural_draft=bool(draft),
                              decode_route_readbacks=0, tokens=[1], eos=True, prompt_tokens=20,
                              decode_windows=[1]+[0]*7, proposed=0, accepted=0, recorded_ahead=0,
                              draft_calls=0, decode_rows=1, misses=n+1, decode_misses=n,
                              decode_uploaded_bytes=n*EXPERT_BYTES, uploaded_bytes=(n+1)*EXPERT_BYTES,
                              decode_ms=10, prefill_ms=10)
                for i in (0, 1):
                    records.append(dict(case=case, draft=draft, variant=variant, round=i,
                                        capacity=plan, bytes=sum(plan)*EXPERT_BYTES, wall_ms=22,
                                        tail_ms=1, report=report.copy()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layout.jsonl"

            def read(rows):
                path.write_text("".join(json.dumps(x)+"\n" for x in rows), encoding="utf-8")
                return trials(path, 1, self.curves, self.old)

            self.assertEqual(len(read(records)), len(records))
            for rows in [records[:-1], records+[records[0]]]:
                with self.assertRaises(ValueError):
                    read(rows)
            for key, value in (("tokens", [2]), ("decode_uploaded_bytes", 1), ("accepted", 1)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    bad = dict(records[-1], report={**records[-1]["report"], key: value})
                    read(records[:-1]+[bad])
