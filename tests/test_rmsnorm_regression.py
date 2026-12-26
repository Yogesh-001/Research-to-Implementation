"""Paper fidelity and implementation-convention comparisons without provider calls."""

import math
import unittest

from benchmarks.rmsnorm_regression import VALUES, P, EPS, partial_rms_reference, assert_matches


class RMSNormRegressionTests(unittest.TestCase):
    def test_paper_uses_ceiling(self):
        k, expected = partial_rms_reference(VALUES, P)
        self.assertEqual(k, 5)
        assert_matches(k, expected)

    def test_floor_reference_is_distinct_not_a_paper_defect(self):
        k, expected = partial_rms_reference(VALUES, P, rounding="floor")
        self.assertEqual(k, 4)
        assert_matches(k, expected, rounding="floor")
        with self.assertRaises(AssertionError):
            assert_matches(k, expected)
        _, paper = partial_rms_reference(VALUES, P)
        self.assertGreater(max(abs(a-b) for a,b in zip(expected, paper)), 97)

    def test_integer_count_agrees(self):
        values = (1., 2., 3., 4.)
        self.assertEqual(partial_rms_reference(values, .5),
                         partial_rms_reference(values, .5, rounding="floor"))

    def test_tiny_ratio_uses_nonempty_ceiling(self):
        self.assertEqual(partial_rms_reference(VALUES, .001)[0], 1)
        with self.assertRaises(ValueError):
            partial_rms_reference(VALUES, .001, rounding="floor")

    def test_correct_count_but_wrong_values_rejected(self):
        with self.assertRaises(AssertionError):
            assert_matches(5, [0.] * len(VALUES))

    def test_nonfinite_values_rejected(self):
        with self.assertRaises(AssertionError):
            assert_matches(5, [float("nan")] * len(VALUES))

    def test_zero_rms_requires_explicit_stabilization(self):
        with self.assertRaises(ValueError):
            partial_rms_reference([0., 0.], .5, 0.)
        self.assertEqual(partial_rms_reference([0., 0.], .5, EPS)[1], (0., 0.))


if __name__ == "__main__":
    unittest.main()
