"""test_con_poly_zono_queries - a capsule's constrained polynomial zonotope, intersection, difference
"""

# Authors:       Claude Sonnet 5.6
# Written:       24-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contSet/@capsule/conPolyZono.m
# CORA: contSet/@conPolyZono/isIntersecting_.m
# CORA: contSet/@conPolyZono/minkDiff.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class ConPolyZonoQueries(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    # the generator of the capsule, then r times the axes
    def test_the_capsule(self):
        C = cora.sets.Capsule(np.array([1.0, 0.0]), np.array([2.0, 0.0]), 0.5)
        self.assertEqual(C.con_poly_zono().dim, 2)
        self.assertEqual(cora.sets.ConPolyZono(C).dim, 2)

    # a far halfspace and a far box are proven disjoint
    def test_is_intersecting(self):
        S = square()
        self.assertFalse(S.is_intersecting(cora.sets.Polytope(np.array([[-1.0, 0.0]]),
                                                              np.array([-3.0]))))
        self.assertTrue(S.is_intersecting(cora.sets.Interval(np.array([0.0, 0.0]),
                                                             np.array([3.0, 3.0]))))

    # a near partner meets, a far one is proven disjoint
    def test_is_intersecting_a_set(self):
        S = square()
        self.assertTrue(S.is_intersecting(cora.sets.Zonotope(np.zeros(2), np.eye(2))))
        self.assertFalse(S.is_intersecting(cora.sets.Zonotope(np.array([9.0, 0.0]), np.eye(2))))
        with self.assertRaises(cora.errors.Noops):
            S.is_intersecting(cora.sets.Ellipsoid(np.eye(2)))

    # a point shifts, a zonotope shrinks, "inner" is refused
    def test_mink_diff(self):
        S = square()
        np.testing.assert_allclose(np.ravel(S.mink_diff(np.array([1.0, 0.0])).c), [-1.0, 0.0])
        Z = cora.sets.Zonotope(np.zeros(2), 0.5 * np.eye(2))
        self.assertEqual(S.mink_diff(Z).dim, 2)
        with self.assertRaises(cora.errors.NotSupported):
            S.mink_diff(Z, "inner")


# the square [-1, 1]^2
def square():
    return cora.sets.ConPolyZono(cora.sets.Zonotope(np.zeros(2), np.eye(2)))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
