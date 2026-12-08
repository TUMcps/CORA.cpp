"""test_contains_points - contains(points) answers one flag per point, in every class

A set's contains takes points (..., N, n) or one point (n) and returns a bool array of shape (..., N)
(a bool for one point); it agrees with contains of each single point, answers an empty array for no
points, and "p in S" gives one bool for all points.
"""

# Authors:       Claude Sonnet 5.5
# Written:       08-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: CORA's contains answers one logical per point; the mask and its shape are CORA.cpp's.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class ContainsPoints(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    # a flag per point, equal to the answer for the point alone
    def test_a_flag_per_point(self):
        P = points()
        for name, S, expected in cases():
            with self.subTest(name):
                mask = S.contains(P)
                self.assertEqual(mask.dtype, np.bool_)
                self.assertEqual(mask.shape, (4,))
                np.testing.assert_array_equal(mask, expected)
                for k in range(4):
                    one = S.contains(P[k])
                    self.assertIsInstance(one, bool)
                    self.assertEqual(one, bool(mask[k]))

    # the shape of the points without the last axis
    def test_the_shape_of_the_points(self):
        P = points()
        for name, S, expected in cases():
            with self.subTest(name):
                grid = S.contains(P.reshape(2, 2, 2))
                self.assertEqual(grid.shape, (2, 2))
                np.testing.assert_array_equal(grid.reshape(4), expected)

    # no points give no flags
    def test_no_points(self):
        for name, S, _ in cases():
            with self.subTest(name):
                self.assertEqual(S.contains(np.zeros((0, 2))).shape, (0,))
                self.assertEqual(S.contains(np.zeros((3, 0, 2))).shape, (3, 0))

    # "p in S" is one bool for all the points
    def test_in_is_all_points(self):
        P = points()
        for name, S, expected in cases():
            with self.subTest(name):
                self.assertIs(P in S, bool(np.all(expected)))
                self.assertIs(P[0] in S, bool(expected[0]))

    # a tolerance and a wrong dimension are refused as before
    def test_refusals(self):
        for name, S, _ in cases():
            with self.subTest(name):
                # a polygon takes no tolerance but 0
                error = cora.errors.NotSupported if name == "Polygon" else cora.errors.WrongValue
                with self.assertRaises(error):
                    S.contains(points(), tol=-1.0)
                with self.assertRaises(cora.errors.DimensionMismatch):
                    S.contains(np.zeros((2, 3)))

    # the polynomial level set is no ContSet and answers the same way
    def test_poly_level_set(self):
        line = cora.sets.PolyLevelSet(
            np.array([[1.0, 0.0]]), np.array([1.0]), np.array([[1, 0], [0, 1]]), 2
        )
        P = np.array([[1.0, -0.5], [0.5, 0.0], [1.0, 0.9], [1.0, 2.0]])
        np.testing.assert_array_equal(line.contains(P), [True, False, True, False])
        self.assertIsInstance(line.contains(P[0]), bool)
        self.assertEqual(line.contains(np.zeros((0, 2))).shape, (0,))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def points():
    """Four points: the center, one inside, one far outside, one inside."""
    return np.array([[0.0, 0.0], [0.5, 0.5], [3.0, 3.0], [-0.5, 0.2]])


def cases():
    """A set of each class around the origin and the flags it answers for points()."""
    mixed = np.array([True, True, False, True])
    Z = cora.sets.Zonotope(np.zeros(2), np.eye(2))
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    r2 = cora.tensor.Expr.var(0) ** 2 + cora.tensor.Expr.var(1) ** 2 - 2.25
    return [
        ("Zonotope", Z, mixed),
        ("Interval", cora.sets.Interval(-np.ones(2), np.ones(2)), mixed),
        ("Capsule", cora.sets.Capsule(np.zeros(2), np.array([1.0, 0.0]), 1.0), mixed),
        ("Ellipsoid", cora.sets.Ellipsoid(np.zeros(2), np.eye(2)), mixed),
        (
            "Polytope (halfspaces)",
            cora.sets.Polytope(np.vstack([np.eye(2), -np.eye(2)]), np.ones(4)),
            mixed,
        ),
        ("Polytope (vertices)", cora.sets.Polytope(corners), mixed),
        ("ConZonotope", cora.sets.ConZonotope(Z), mixed),
        ("ZonoBundle", cora.sets.ZonoBundle([Z, Z]), mixed),
        ("LevelSet", cora.sets.LevelSet(r2, 2, "<="), mixed),
        ("Polygon", cora.sets.Polygon(corners), mixed),
        ("EmptySet", cora.sets.EmptySet(2), np.zeros(4, dtype=bool)),
        ("Fullspace", cora.sets.Fullspace(2), np.ones(4, dtype=bool)),
    ]


# ===========================================  MAIN  =========================================== #


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------  END OF CODE  ----------------------------------------- #
