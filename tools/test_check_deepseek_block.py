"""Small CPU checks for the optional DeepSeek reference environment."""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

try:
    import check_deepseek_block as check
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "ml_dtypes"):
        raise
    check = None


@unittest.skipIf(check is None, "requires the DeepSeek reference dependencies")
class DeepSeekReferenceTests(unittest.TestCase):
    def test_engram_table_selection_and_hashes(self):
        np = check.np
        vocab = np.arange(129280, dtype=np.int64)
        vocab[list(check.TOKENS)] = [0, 15844, 1751, 3]
        for layer, expected in [(1, [5702652, 131476717, 380066193]),
                                (14, [14361964, 132225184, 372375971])]:
            ids = check.engram_rows(vocab, layer)
            np.testing.assert_array_equal(ids[0, [0, 8, 23]], expected)
            self.assertEqual(len(np.unique(ids)), 96)
            self.assertLess(ids.max(), check.ENGRAM[layer][1])
        with self.assertRaises(ValueError):
            check.engram_rows(vocab, 13)

    def test_history_is_causal_and_relative_to_the_shared_rows(self):
        mask = check.selected_mask([[], [0], [0], [0, 1]], 2)
        check.np.testing.assert_array_equal(mask, [[0, 0], [1, 0], [1, 0], [1, 1]])
        for row in ([1], [128], [], [0, 0]):
            with self.assertRaises(ValueError):
                check.selected_mask([[], row], 2)
        with self.assertRaises(ValueError):
            check.selected_mask([[], [0], [0], [1, 0]], 2)

    def test_ratio_one_visibility_and_candidate_budget(self):
        mask = check.selected_mask([[0], [0, 1], [0, 1, 2]], 3, ratio=1)
        check.np.testing.assert_array_equal(mask, check.np.tri(3, dtype=bool))
        with self.assertRaises(ValueError):
            check.selected_mask([[1]], 2, ratio=1)
        scores = check.np.full(2048 * 8 + 1, 2., dtype=check.np.float32)
        scores[:7] = 0
        scores[7] = 4
        scores[8:16] = 1
        scores[-1] = 0
        self.assertEqual(check.candidate_blocks(scores[:8]), [0])
        self.assertEqual(check.candidate_blocks(scores[:9]), [0, 1])
        self.assertEqual(check.candidate_blocks(scores), [0] + list(range(2, 2049)))

    def test_rejects_reported_consumer_reuploads_and_duplicate_indices(self):
        reports = [dict(layer=i, model=check.REPO, revision=check.REVISION,
                        tokens=check.TOKENS) for i in range(21)]
        for source in (2, 8, 14):
            for i in range(source, source + 6):
                reports[i]["shared_attention"] = dict(source_layer=source, kv_rows=2, index_entries=4,
                                                       uploaded_bytes=592 if i == source else 0)
            reports[source].update(compressed=[], indices=[], index_scores=[])
        reports[20].update(compressed=[], indices=[], index_scores=[],
                           shared_attention=dict(source_layer=20, kv_rows=4, index_entries=10,
                                                 uploaded_bytes=1192))
        with self.assertRaisesRegex(ValueError, "candidate ownership"):
            check.check_shared_reports(reports)
        reports[20]["candidate_blocks"] = [[0]] * 4
        check.check_shared_reports(reports)
        reports[4]["shared_attention"]["uploaded_bytes"] = 592
        with self.assertRaisesRegex(ValueError, "block 4"):
            check.check_shared_reports(reports)
        reports[4]["shared_attention"]["uploaded_bytes"] = 0
        reports[9]["shared_attention"]["source_layer"] = 2
        with self.assertRaisesRegex(ValueError, "block 9"):
            check.check_shared_reports(reports)
        reports[9]["shared_attention"]["source_layer"] = 8
        reports[7]["indices"] = []
        with self.assertRaisesRegex(ValueError, "block 7"):
            check.check_shared_reports(reports)

    def test_isolated_input_uses_the_correct_group(self):
        reports = [dict(streams=[[0] * 4] * 4, next_pre=[[0] * 4] * 4) for _ in range(20)]
        for i in (2, 8, 14):
            reports[i].update(compressed=[[i]], indices=[[0]])
        for i in (2, 8, 14):
            self.assertNotIn("shared", check.replay_input(reports, i))
            for layer in range(i + 1, i + 6):
                rows, ids = check.replay_input(reports, layer)["shared"]
                self.assertEqual(rows.tolist(), [[i]])
                self.assertEqual(ids, [[0]])
        self.assertEqual(check.source_layer(20), 20)
        with self.assertRaises(ValueError):
            check.source_layer(21)

    def test_drift_probes_vary_one_input_at_a_time(self):
        gpu = {"streams": 1, "next_pre": 2, "shared": 3}
        cpu = {"streams": 4, "next_pre": 5, "shared": 6}
        probes = dict(check.drift_inputs(cpu, gpu))
        self.assertEqual(probes["isolated"], gpu)
        self.assertEqual(probes["chained"], cpu)
        for key in gpu:
            self.assertEqual(probes[key], {**gpu, key: cpu[key]})
        self.assertNotIn("shared", dict(check.drift_inputs(cpu, {"streams": 1, "next_pre": 2})))

    def test_route_control_requires_matching_expert_order(self):
        actual = [{"experts": [[1, 2]]}]
        self.assertIsNone(check.route_control(None, actual, 1, {}))
        previous = {"ffn": (), "experts": [[2, 1]]}
        self.assertIsNone(check.route_control(None, actual, 1, previous))

    def test_route_control_keeps_the_previous_cpu_inputs(self):
        np = check.np
        gpu = dict(experts=[[1]], weights=[[0.25]], streams=[[2.]])
        original = np.ones((1, 1, 1))
        previous = dict(experts=np.array([[1]]), streams=original, ffn=(1, 2, 3, 4))
        replacement = original * 2
        with patch.object(check, "read", return_value={}), redirect_stdout(StringIO()), \
                patch.object(check, "expert_streams", return_value=replacement) as replay:
            probe = check.route_control(Path("."), [gpu], 1, previous)
        self.assertIs(probe["streams"], replacement)
        self.assertIs(previous["streams"], original)
        self.assertEqual(replay.call_args.args[1], 0)
        np.testing.assert_array_equal(replay.call_args.args[4], gpu["weights"])
        self.assertEqual(replay.call_args.args[5:], previous["ffn"])

    def test_wide_qk_returns_rounded_fp32_scores(self):
        np = check.np
        q = np.ones((1, 2, 512), dtype=np.float32)
        kv = np.zeros((2, 512), dtype=np.float32)
        kv[0, :3] = [2**27, 1, -(2**27)]
        kv[1, :2] = [2**27, 1]
        np.testing.assert_array_equal(check.query_key_scores(q, kv), q @ kv.T)
        with patch.object(check, "WIDE_QK", True):
            scores = check.query_key_scores(q, kv)
        self.assertEqual(scores.dtype, np.float32)
        np.testing.assert_array_equal(scores, [[[1, 2**27], [1, 2**27]]])

    def test_minimum_error_bounds(self):
        gap = check.reference_gap([[0], [1], [-1], [4]], [[0], [1], [1], [5]])
        check.np.testing.assert_allclose(gap, [0, 0, 1, 1 / 9])

    def test_fp4_rounds_midpoints_to_even_and_separates_scale_groups(self):
        np = check.np
        for width in (16, 32):
            data = np.zeros((2, width), dtype=np.float32)
            data[0, :8] = [6, 0.25, 0.75, 1.25, 1.75, -2.5, 3.5, -5]
            data[1, :2] = [12, 0.75]
            output = check.fp4(data, width)
            np.testing.assert_array_equal(output[0, :8], [6, 0, 1, 1, 2, -2, 4, -4])
            np.testing.assert_array_equal(output[1, :2], [12, 1])


if __name__ == "__main__":
    unittest.main()
