"""test_con_poly_zono_rand_point - random points of a ConPolyZono in Python.

The bindings forward: points of both types lie on the unit circle that the constraint describes.
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contSet/@conPolyZono/randPoint_.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class RandPoint(unittest.TestCase):
    def test_circle(self):
        S = cora.sets.ConPolyZono(np.zeros(2), np.eye(2), [[1, 0], [0, 1]],
                                  np.array([[1.0, 1.0]]), np.array([1.0]), [[2, 0], [0, 2]],
                                  np.zeros((0, 2)))
        for kind in ["standard", "extreme"]:
            P = S.rand_point(8, kind)
            self.assertEqual(P.shape, (8, 2))
            self.assertTrue(np.allclose(np.sum(P ** 2, axis=1), 1.0))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
