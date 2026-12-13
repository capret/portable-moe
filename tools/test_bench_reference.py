"""Offline checks of the reference clients and comparison rules."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench_reference import CASES, compare, model_id, parse_args, validate
from compare_engines import table


def reply(prompt):
    short = prompt == CASES["primes"][0]
    answer = "2, 3, 5, 7, 11, 13, 17, 19" if short else "Bin 17 has **119 grams**."
    # Different server template, and one more API token than timed decode steps.
    count = 39 if short else 616
    return {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": count, "completion_tokens": 11},
            "timings": {"cache_n": 0, "prompt_n": count, "prompt_ms": 100,
                        "prompt_per_second": count * 10, "predicted_n": 11,
                        "predicted_ms": 200, "predicted_per_second": 50}}


class ComparisonTest(unittest.TestCase):
    def test_strata_protocol_and_report(self):
        requests = []

        def request(req, timeout):
            self.assertEqual(req.full_url, "http://127.0.0.1:8080/v1/chat/completions")
            job = json.loads(req.data)
            self.assertEqual(job["model"], "strata-alias")
            self.assertFalse(job["cache_prompt"])
            self.assertFalse(job["stream"])
            self.assertFalse(job["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(job["reasoning_effort"], "off")
            prompt = job["messages"][0]["content"]
            requests.append((prompt, job["max_tokens"]))
            return io.BytesIO(json.dumps(reply(prompt)).encode())

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trials.jsonl"
            args = parse_args(["--engine", "strata", "--model", "strata-alias", "--pack", "Compact",
                               "--backend", "HIP", "--build", "fixture", "--context", "8192",
                               "--draft", "mtp", "--rounds", "2", "--output", str(path)])
            with patch("bench_reference.read_json", return_value={"data": [{"id": "strata-alias"}]}) as get, \
                    patch("smoke_qwen.urlopen", side_effect=request):
                compare(args)
                get.assert_called_once_with("http://127.0.0.1:8080/v1/models")
            self.assertEqual(requests, [case for case in CASES.values() for _ in range(3)])
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 4)
            summary = table([path])
            self.assertIn("strata | fixture | HIP | Compact | 8192 | mtp", summary)
            self.assertIn("50.00 | 0.300", summary)
            path.write_text("\n".join(lines[:-1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                table([path])

    def test_model_selection(self):
        models = [{"id": "other"}, {"id": "Qwen4_35B_A3B-Compact"}]
        self.assertEqual(model_id(models, None), models[1]["id"])
        for name in ("unknown", None):
            with self.assertRaises(ValueError):
                model_id(models + [{"id": "Qwen4-35B-A3B-Balanced"}], name)

    def test_invalid_results(self):
        prompt, limit = CASES["log"]
        result = dict(reply(prompt), prompt=prompt, max_tokens=limit, answer="119 grams",
                      finish_reason="stop")
        self.assertTrue(validate("log", result, "strata"))
        with self.assertRaises(ValueError):
            validate("log", dict(result, timings={**result["timings"], "draft_n": 5}), "strata", "off")
        self.assertFalse(validate("log", dict(result, answer="118 grams"), "strata"))
        with self.assertRaises(ValueError):
            validate("log", result, "llama.cpp")
        for invalid in ({"cache_n": 1}, {"cache_n": None}, {"predicted_per_second": None},
                        {"predicted_ms": float("nan")}, {"prompt_n": 615}):
            with self.assertRaises(ValueError):
                validate("log", dict(result, timings={**result["timings"], **invalid}), "strata")
        result["usage"]["prompt_tokens_details"] = {"cached_tokens": 5}
        with self.assertRaises(ValueError):
            validate("log", result, "strata")


if __name__ == "__main__":
    unittest.main()
