"""test_zonotope_contains_search - the searches for a counterexample of Zonotope.contains in Python

Only a false of "sampling", "sampling:primal", "sampling:dual" and "opt" is certain.
"""

# Authors:       Claude Sonnet 5.6
# Written:       01-January-2027
# Last update:   ---
# Reviewed:      ---

# CORA authors: Adrian Kulmburg, Ivan Brkan
# CORA: contSet/@zonotope/contains_.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.sets import Ellipsoid, Zonotope


SEARCHES = ("sampling", "sampling:primal", "sampling:dual", "opt")


def square(r):
    return Zonotope([0.0, 0.0], [[r, 0.0], [0.0, r]])


class Searches(unittest.TestCase):
    def test_squares_in_a_diamond(self):
        Z = Zonotope([0.0, 0.0], [[1.0, 1.0], [1.0, -1.0]])
        for method in SEARCHES:
            self.assertTrue(Z.contains(square(1.0), method))
            self.assertFalse(Z.contains(square(1.5), method))
            self.assertFalse(Z.contains(square(1.5), method, cora.Rng(1), 20))
            self.assertTrue(Z.contains(square(1.04), method, cora.Rng(1), tol=0.1))
        self.assertTrue(Z.contains(square(1.0), "approx:stDual"))
        self.assertFalse(Z.contains(square(1.5), "approx:stDual"))

    def test_discs(self):
        # radius 0.1 lies in the square, radius 3 does not
        Z = square(1.0)
        small = Ellipsoid([0.0, 0.0], 0.01 * np.eye(2))
        large = Ellipsoid([0.0, 0.0], 9.0 * np.eye(2))
        for method in ("exact", "approx", "sampling", "sampling:dual"):
            self.assertTrue(Z.contains(small, method))
            self.assertFalse(Z.contains(large, method))
        self.assertFalse(Z.contains(large, "sampling", cora.Rng(2), 30))

    def test_refused(self):
        Z = square(1.0)
        with self.assertRaises(cora.errors.NoSpecificAlg):
            Z.contains(np.array([0.0, 0.0]), "sampling")
        with self.assertRaises(cora.errors.NoSpecificAlg):
            Z.contains(Ellipsoid([0.0, 0.0], np.eye(2)), "opt")
        with self.assertRaises(cora.errors.WrongValue):
            Z.contains(Z, "opt", cora.Rng(0), 0)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
