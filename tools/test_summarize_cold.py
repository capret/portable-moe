import unittest

from bench_cold import CASES, LENGTHS, digest, messages, rates
from summarize_cold import CONTROLS, reference_trials, validate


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

    def test_five_engines_and_speculative_parity(self):
        trials = []
        for row in self.rows:
            data = dict(row, output_sha256="target", text_sha256="text")
            trials.append(data)
            if row["engine"] == "native":
                trials.append(dict(data, engine="dflash"))
            elif row["engine"] == "llama":
                trials.append(dict(data, engine="llama-vk", output_sha256="other"))
        self.assertEqual(validate(trials[::-1]), trials)
        targets = [r for r in trials if r["engine"] in ("native", "dflash")]
        controls = reference_trials(trials, CONTROLS)
        self.assertEqual(validate(targets + controls), trials)
        self.assertEqual(len(reference_trials(trials, {"llama"})), len(CASES))
        with self.assertRaisesRegex(ValueError, "missing reference engines"):
            reference_trials(self.rows, CONTROLS)
        for field in ("text_sha256", "output_sha256"):
            changed = trials.copy()
            changed[1] = dict(changed[1], **{field: "different"})
            with self.assertRaisesRegex(ValueError, "speculative outputs"):
                validate(changed)
        trials[3]["prompt_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "GGUF inputs"):
            validate(trials)

    def test_shifted_lookups_require_matching_controls_and_position(self):
        shifted = [dict(r, messages_sha256=digest(messages(r["case"], 25))) for r in self.rows]
        self.assertEqual(validate(shifted, 25), shifted)
        with self.assertRaisesRegex(ValueError, "message mismatch"):
            validate(shifted)
        shifted[-1] = self.rows[-1]
        with self.assertRaisesRegex(ValueError, "message mismatch"):
            validate(shifted, 25)

    def test_no_mixing_kv_settings_between_cases(self):
        for trial in self.rows:
            if trial["case"] == "200k":
                trial["kv"] = "f16"
        with self.assertRaisesRegex(ValueError, "mixed KV settings"):
            validate(self.rows)

    def test_duplicate_missing_and_mismatched_trials(self):
        for rows in [self.rows + self.rows[:1], self.rows[:-1], []]:
            with self.assertRaises(ValueError):
                validate(rows)
        for field, value in [("prompt_sha256", "mismatch"), ("messages_sha256", "mismatch"),
                             ("context", 2048), ("decode_tps", 11.0), ("prefill_tps", float("nan"))]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate([{**self.rows[0], field: value}] + self.rows[1:])
