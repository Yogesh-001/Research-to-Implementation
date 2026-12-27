import math
import unittest

from benchmarks.rope_reference import rotate, dot, relative_dot


class RoPEReferenceTests(unittest.TestCase):
    def test_position_zero_identity(self):
        x = (1., -2., 3., 4.)
        self.assertEqual(rotate(x, 0), x)

    def test_pair_rotation_and_frequency(self):
        result = rotate((1., 0., 1., 0.), 1)
        for actual, expected in zip(result, (math.cos(1), math.sin(1),
                                             math.cos(.01), math.sin(.01))):
            self.assertAlmostEqual(actual, expected, places=14)

    def test_norm_preservation_and_inverse(self):
        x = (1., -3., 2., 5., -1., 7.)
        y = rotate(x, 19)
        self.assertAlmostEqual(dot(y, y), dot(x, x), places=11)
        for a, b in zip(rotate(y, -19), x):
            self.assertAlmostEqual(a, b, places=12)

    def test_relative_inner_product(self):
        q, k = (1., 2., -3., 4.), (-2., 5., 1., 3.)
        for m, n in ((0, 0), (2, 7), (20, 3), (1023, 2048)):
            with self.subTest(m=m, n=n):
                observed = dot(rotate(q, m), rotate(k, n))
                self.assertAlmostEqual(observed, relative_dot(q, k, m, n), places=10)
                shifted = dot(rotate(q, m + 31), rotate(k, n + 31))
                self.assertAlmostEqual(observed, shifted, places=10)

    def test_invalid_dimensions(self):
        for x in ((), (1.,), (1., 2., 3.)):
            with self.assertRaises(ValueError):
                rotate(x, 1)


if __name__ == "__main__":
    unittest.main()
