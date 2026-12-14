"""Small CPU checks for the optional DeepSeek reference environment."""
import unittest

try:
    import check_deepseek_block as check
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "ml_dtypes"):
        raise
    check = None


@unittest.skipIf(check is None, "requires the DeepSeek reference dependencies")
class DeepSeekReferenceTests(unittest.TestCase):
    def test_history_is_causal_and_relative_to_the_shared_rows(self):
        mask = check.selected_mask([[], [0], [0], [0, 1]], 2)
        check.np.testing.assert_array_equal(mask, [[0, 0], [1, 0], [1, 0], [1, 1]])
        for row in ([1], [128], [], [0, 0]):
            with self.assertRaises(ValueError):
                check.selected_mask([[], row], 2)
        with self.assertRaises(ValueError):
            check.selected_mask([[], [0], [0], [1, 0]], 2)

    def test_rejects_reported_consumer_reuploads_and_duplicate_indices(self):
        reports = [dict(layer=i, model=check.REPO, revision=check.REVISION,
                        tokens=check.TOKENS) for i in range(8)]
        for i in range(2, 8):
            reports[i]["shared_attention"] = dict(source_layer=2, kv_rows=2, index_entries=4,
                                                   uploaded_bytes=592 if i == 2 else 0)
        reports[2].update(compressed=[], indices=[], index_scores=[])
        check.check_shared_reports(reports)
        reports[4]["shared_attention"]["uploaded_bytes"] = 592
        with self.assertRaisesRegex(ValueError, "block 4"):
            check.check_shared_reports(reports)
        reports[4]["shared_attention"]["uploaded_bytes"] = 0
        reports[7]["indices"] = []
        with self.assertRaisesRegex(ValueError, "block 7"):
            check.check_shared_reports(reports)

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
