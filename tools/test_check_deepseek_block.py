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
