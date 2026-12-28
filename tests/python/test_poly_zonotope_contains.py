"""test_poly_zonotope_contains - proven containment of polynomial zonotopes in Python.

The bindings return the mask of the points and the pair (contained, certain) of a set.
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contSet/@polyZonotope/contains_.m
# CORA: contSet/@conPolyZono/contains_.m
# CORA: contSet/@polyZonotope/innerApprox.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Contains(unittest.TestCase):
    def test_points_and_sets(self):
        pZ = cora.sets.PolyZonotope(
            np.zeros(2), np.array([[1.0, 0.0], [0.0, 1.0]]), np.zeros((0, 2)), [[1, 0], [0, 1]], [1, 2]
        )
        self.assertTrue(np.all(pZ.contains(np.array([0.2, 0.2]), "approx")))
        box = cora.sets.Interval(np.array([-0.3, -0.3]), np.array([0.3, 0.3]))
        self.assertEqual(pZ.contains_certified(box), (True, True))
        away = cora.sets.Interval(np.array([3.0, 3.0]), np.array([4.0, 4.0]))
        self.assertEqual(pZ.contains_certified(away), (False, True))

    def test_inner_approx(self):
        pZ = cora.sets.PolyZonotope(np.zeros(1), np.array([[1.0]]), np.array([[0.5]]), [[1]], [1])
        boxes = pZ.inner_approx(0.1)
        self.assertTrue(boxes)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
