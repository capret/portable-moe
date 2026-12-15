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
    def test_ordered_engram_cancels_in_wide_precision(self):
        np = check.np
        x = np.ones((1, 4, 5120), dtype=np.float32)
        weight = np.zeros((4, 5120), dtype=np.float32)
        weight[:, :3] = [2**25, 1, -(2**25)]
        with patch.object(check, "ORDERED", True):
            result = check.engram_gate(x, x, weight, x[:, :1])
        # The signed dot is one. Losing that unit before cancellation
        # would move the updated stream to a different BF16 value.
        self.assertTrue(np.all(result == np.float32(1.53125)))

    def test_ordered_attention_odd_tail_is_independent_of_masked_columns(self):
        np = check.np
        # This seven-key case crosses a BF16 midpoint if summed left to right.
        scores = np.array([0., -1.671031, -0.26192284, -2.6171327, -4.828451,
                           -3.634891, -1.6323767], dtype=np.float32)
        for gap in [0, 1, 5, 64]:
            visible = np.ones(7 + gap, dtype=bool)
            visible[3:3 + gap] = False
            row = np.full(len(visible), 99., dtype=np.float32)
            row[visible] = scores
            values = np.zeros((len(visible), 1), dtype=np.float32)
            values[0] = 1.
            with patch.object(check, "ORDERED", True):
                output = check.ordered_attention(row[None, None, :], visible[None, :],
                                                 values, np.array([-100.], dtype=np.float32))
            self.assertEqual(output.item(), 0.44140625)

    def test_decode_checks_token_feedback_and_requires_all_new_layers(self):
        tokens = list(check.TOKENS)
        steps = [dict(tokens=tokens, next_token=42, layers=[]),
                 dict(tokens=tokens + [42], next_token=8, layers=[{}] * check.LAYERS)]
        trace = dict(tokens=tokens, generated=[42, 8], steps=steps)
        self.assertEqual(check.decode_inputs(trace), (*tokens, 42))
        steps[1]["tokens"][-1] = 7
        with self.assertRaisesRegex(ValueError, "feedback"):
            check.decode_inputs(trace)
        steps[1]["tokens"][-1] = 42
        steps[1]["layers"].pop()
        with self.assertRaisesRegex(ValueError, "missing block"):
            check.decode_inputs(trace)
        trace["generated"][0] = 1
        with self.assertRaisesRegex(ValueError, "invalid greedy"):
            check.decode_inputs(trace)

    def test_decoder_comparison_checks_every_layer_and_nonwinning_logits(self):
        def trace():
            layer = dict(experts=list(range(6)), weights=[0.25] * 6, attention=[0.] * 5120,
                         streams=[0.] * 20480, next_pre=[0.] * 4)
            step = dict(tokens=[10], next_token=0, model=check.REPO, revision=check.REVISION,
                        layers=[layer], logits=[1.] + [0.] * 129279)
            return dict(tokens=[10], generated=[0], steps=[step])

        gpu, cpu = trace(), trace()
        gpu["wgpu"] = dict(adapter="test", dispatches=5)
        step = gpu["steps"][0]
        with patch.object(check, "LAYERS", 1), redirect_stdout(StringIO()):
            check.compare_decoders(gpu, cpu)
            for field in step["layers"][0]:
                row = step["layers"][0][field]
                saved = row[-1]
                row[-1] = 30
                with self.assertRaisesRegex(ValueError, field):
                    check.compare_decoders(gpu, cpu)
                row[-1] = saved
            step["logits"][-1] = 1e-8
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                check.compare_decoders(gpu, cpu)
            step["layers"] = []
            with self.assertRaisesRegex(ValueError, "coverage"):
                check.compare_decoders(gpu, cpu)
            with self.assertRaisesRegex(ValueError, "CPU reference"):
                check.compare_decoders(gpu, gpu)

    def test_timing_counts_only_feedback_and_excludes_pacing(self):
        timing = dict(first_prediction_ms=9000., decode_ms=[250., 750.])
        check.check_timing(timing | dict(decode_tokens_per_second=2.), 3, False)
        check.check_timing(timing, 3, True)
        check.check_timing(timing | dict(decode_ms=[]), 1, False)
        for rate, paced in [(3., False), (2., True), (0.3, False)]:
            with self.assertRaisesRegex(ValueError, "decode rate"):
                check.check_timing(timing | dict(decode_tokens_per_second=rate), 3, paced)
        with self.assertRaisesRegex(ValueError, "decode timings"):
            check.check_timing(timing, 2, False)

    def test_decode_work_checks_cache_and_paced_batch_bounds(self):
        weights = dict(budget_bytes=256, resident_bytes=128, uploaded_bytes=512,
                       hits=2, reused_bytes=256)
        report = dict(dispatches=6, readbacks=2, readback_bytes=256,
                      peak_batch_dispatches=3, peak_projection_terms=4096,
                      dispatch_pause_ms=25, weights=weights)
        with redirect_stdout(StringIO()):
            check.check_decode_work(report)
            on_device = report | dict(readbacks=1, submissions=2, host_waits=2)
            check.check_decode_work(on_device)
            check.check_decode_work(on_device | dict(dispatch_pause_ms=0, host_waits=1))
            with self.assertRaisesRegex(ValueError, "batch counters"):
                check.check_decode_work(on_device | dict(host_waits=1))
            with self.assertRaisesRegex(ValueError, "batch counters"):
                check.check_decode_work(on_device | dict(submissions=1))
            for invalid in [dict(readbacks=1), dict(peak_batch_dispatches=5),
                            dict(peak_projection_terms=9 * 1024**2)]:
                with self.assertRaisesRegex(ValueError, "batch counters"):
                    check.check_decode_work(report | invalid)
            for invalid in [dict(budget_bytes=96), dict(hits=0), dict(resident_bytes=0),
                            dict(expert_uploaded_bytes=513), dict(expert_reused_bytes=257),
                            dict(expert_resident_bytes=129), dict(expert_file_skips=1),
                            dict(initial_budget_bytes=255), dict(expert_evictions=-1),
                            dict(expert_recycled_matrices=3)]:
                with self.assertRaisesRegex(ValueError, "cache counters"):
                    check.check_decode_work(report | {"weights": weights | invalid})
            check.check_decode_work(report | {"dispatch_pause_ms": 0, "peak_batch_dispatches": 6,
                                              "readbacks": 1, "weights": weights | dict(
                                                  hits=0, reused_bytes=0, resident_bytes=0, budget_bytes=0)})

    def test_only_whole_evicted_experts_can_reuse_allocations(self):
        size = 3 * 2304 * 5120 // 32 * 17
        weights = dict(initial_budget_bytes=2 * size, budget_bytes=size, resident_bytes=size,
                       uploaded_bytes=4 * size, expert_uploaded_bytes=4 * size, hits=0,
                       reused_bytes=0, expert_evictions=2, expert_recycled_matrices=3)
        report = dict(dispatches=4, readbacks=1, readback_bytes=512, submissions=2,
                      peak_batch_dispatches=2, peak_projection_terms=4096,
                      dispatch_pause_ms=0, weights=weights)
        with redirect_stdout(StringIO()):
            check.check_decode_work(report)
            for count in [1, 2, 9]:
                with self.assertRaisesRegex(ValueError, "cache counters"):
                    check.check_decode_work(report | {"weights": weights | dict(expert_recycled_matrices=count)})

    def test_extension_rows_preserve_previous_hashes(self):
        np = check.np
        vocab = np.arange(129280, dtype=np.int64) % 99092
        for layer in check.ENGRAM:
            prefix = check.engram_rows(vocab, layer)
            longer = check.engram_rows(vocab, layer, check.TOKENS + (513,))
            np.testing.assert_array_equal(prefix, longer[:-1])
            self.assertEqual(len(set(longer[-1])), 24)
            self.assertFalse(np.any(longer[-1] == longer[-2]))

    def test_head_collapses_only_last_token_and_checks_all_logits(self):
        np = check.np
        state = {"streams": np.zeros((2, 4, 2), np.float32),
                 "next_pre": np.ones((2, 4), np.float32)}
        state["streams"][0] = 10
        state["streams"][1, 0] = [1, 2]
        state["streams"][1, 1] = [2, -1]
        state["next_pre"][1, 1] = 2
        matrix = np.zeros((257, 2), np.float32)
        matrix[-1] = [1, 1]
        scores = check.head_logits({"norm.weight": np.ones(2, np.float32),
                                    "head.weight": matrix}, state)
        self.assertEqual(scores.argmax(), 256)
        self.assertEqual(scores[256], 1.4140625)
        actual = dict(model=check.REPO, revision=check.REVISION, tokens=list(check.TOKENS),
                      next_token=256, logits=scores.tolist())
        with redirect_stdout(StringIO()):
            check.compare_head(actual, scores, exact=True)
            actual["logits"][17] = 0.00001
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                check.compare_head(actual, scores, exact=True)
            actual["next_token"] = 0
            with self.assertRaisesRegex(ValueError, "greedy"):
                check.compare_head(actual, scores, exact=False)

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
                        tokens=check.TOKENS) for i in range(40)]
        for source in (2, 8, 14):
            for i in range(source, source + 6):
                reports[i]["shared_attention"] = dict(source_layer=source, index_source_layer=source,
                                                       kv_rows=2, index_entries=4,
                                                       uploaded_bytes=592 if i == source else 0)
            reports[source].update(compressed=[], indices=[], index_scores=[])
        reports[20].update(compressed=[], index_keys=[], indices=[], index_scores=[],
                           shared_attention=dict(source_layer=20, index_source_layer=20, kv_rows=4,
                                                 index_entries=10, uploaded_bytes=1192))
        with self.assertRaisesRegex(ValueError, "candidate ownership"):
            check.check_shared_reports(reports)
        reports[20]["candidate_blocks"] = [[0]] * 4
        for i in range(21, 40):
            owner = i // 4 * 4
            reports[i]["shared_attention"] = dict(source_layer=20, index_source_layer=owner,
                                                   kv_rows=4, index_entries=10, uploaded_bytes=0)
            if i == owner:
                reports[i].update(indices=[], index_scores=[])
        check.check_shared_reports(reports)
        reports[25]["shared_attention"]["index_source_layer"] = 20
        with self.assertRaisesRegex(ValueError, "block 25"):
            check.check_shared_reports(reports)
        reports[25]["shared_attention"]["index_source_layer"] = 24
        reports[24]["compressed"] = []
        with self.assertRaisesRegex(ValueError, "compressed ownership"):
            check.check_shared_reports(reports)
        del reports[24]["compressed"]
        reports[21]["shared_attention"]["uploaded_bytes"] = 1192
        with self.assertRaisesRegex(ValueError, "block 21"):
            check.check_shared_reports(reports)
        reports[21]["shared_attention"]["uploaded_bytes"] = 0
        reports[23]["candidate_blocks"] = [[0]] * 4
        with self.assertRaisesRegex(ValueError, "candidate ownership"):
            check.check_shared_reports(reports)
        del reports[23]["candidate_blocks"]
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
        reports = [dict(streams=[[0] * 4] * 4, next_pre=[[0] * 4] * 4) for _ in range(40)]
        for source, stop in ((2, 8), (8, 14), (14, 20), (20, 40)):
            reports[source].update(compressed=[[source]], indices=[[source]])
            if source == 20:
                reports[source].update(index_keys=[[20]], candidate_blocks=[[0]])
            self.assertNotIn("shared", check.replay_input(reports, source))
            for layer in range(source + 1, stop):
                shared = check.replay_input(reports, layer)["shared"]
                self.assertEqual(shared["compressed"].tolist(), [[source]])
                owner = (layer - 1) // 4 * 4 if source == 20 else source
                self.assertEqual(shared["indices"], [[owner]])
                if source == 20:
                    self.assertEqual(shared["index_keys"].tolist(), [[20]])
                    if layer % 4 == 0:
                        reports[layer]["indices"] = [[layer]]
        with self.assertRaises(ValueError):
            check.source_layer(40)

    def test_refresh_filters_groups_and_preserves_absolute_positions(self):
        np = check.np
        scores = np.arange(16385, dtype=np.float32)
        # Group one was pruned by the source but scores highest at refresh.
        scores[8:16] = 1e6
        masked = check.filter_candidates(scores, [0] + list(range(2, 2049)))
        self.assertTrue(np.isneginf(masked[8:16]).all())
        self.assertEqual(masked.argmax(), 16384)
        self.assertEqual(len(masked), len(scores))
        with self.assertRaises(ValueError):
            check.filter_candidates(scores, [1])

    def test_ordered_routing_rounds_normalization_before_scaling(self):
        np = check.np
        logits = np.array([[5.2559395, -1.5109043, -1.5234767, -1.4752216,
                            -1.4949062, -1.5097584, -30.]], dtype=np.float32)
        bias = np.zeros(7, dtype=np.float32)
        with patch.object(check, "ORDERED", True):
            ids, weights = check.route(logits, bias)
            np.testing.assert_array_equal(ids, [[0, 3, 4, 5, 1, 2]])
            self.assertEqual(weights.dtype, np.float32)
            self.assertEqual(weights[0, 4], np.float32(0.14771654))
            # Bias selects the winners but never contributes to their weights.
            bias[0] = 100
            np.testing.assert_array_equal(check.route(logits, bias)[1], weights)
        self.assertEqual(check.route(logits, bias)[1][0, 4], np.float32(0.14771655))

    def test_ordered_rms_normalizes_before_applying_weights(self):
        np = check.np
        x = np.array([[0.88671875, -0.036376953125, 1.5625, 1.6796875]], np.float32)
        weight = np.array([1.90625, 3.921875, 2.21875, 0.84375], np.float32)
        with patch.object(check, "ORDERED", True):
            self.assertEqual(check.rms(x, weight)[0, 3], 1.1484375)
        self.assertEqual(check.rms(x, weight)[0, 3], 1.15625)

    def test_exact_rejects_one_ulp_inside_relative_tolerance(self):
        np = check.np
        fields = ("weights", "attention", "next_pre", "streams")
        ref = {name: np.array([[0.1]], np.float32) for name in fields}
        ref.update(tokens=[0], experts=[[1]])
        actual = {name: [[0.1]] for name in fields}
        actual.update(tokens=[0], experts=[[1]])
        with redirect_stdout(StringIO()):
            check.compare(actual, ref, exact=True)
            actual["next_pre"] = [[float(np.nextafter(np.float32(0.1), np.float32(1)))]]
            check.compare(actual, ref)
            with self.assertRaisesRegex(ValueError, "unequal FP32 values.*next_pre"):
                check.compare(actual, ref, exact=True)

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
