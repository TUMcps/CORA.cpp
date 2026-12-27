"""test_ellipsoid_cuts_and_directions - the cuts, distances and directions of Ellipsoid in Python

Intersection, distance, containment, sums and differences by directions, boundary points, and the
conversions to other sets.
"""

# Authors:       Claude Sonnet 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Victor Gassmann
# CORA: contSet/@ellipsoid/and_.m
# CORA: contSet/@ellipsoid/distance.m
# CORA: contSet/@ellipsoid/contains_.m
# CORA: contSet/@ellipsoid/isIntersecting_.m
# CORA: contSet/@ellipsoid/plus.m
# CORA: contSet/@ellipsoid/minkDiff.m
# CORA: contSet/@ellipsoid/private/priv_lplus.m
# CORA: contSet/@ellipsoid/private/priv_lminkDiff.m
# CORA: contSet/@ellipsoid/private/priv_boundary.m
# CORA: contSet/@ellipsoid/polygon.m
# CORA: contSet/@ellipsoid/levelSet.m
# CORA: contSet/@ellipsoid/conPolyZono.m
# CORA: contSet/@ellipsoid/polyZonotope.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class CutsAndDirections(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.E1 = ellipsoid([[4.0, 1.0], [1.0, 2.0]], [1.0, 2.0])
        self.E2 = ellipsoid([[2.0, -1.0], [-1.0, 3.0]], [0.0, 1.0])

    def test_intersection(self):
        # the values of CORA: the outer intersection of two ellipsoids, and a hyperplane
        R = self.E1.intersect(self.E2)
        np.testing.assert_allclose(R.q, [0.149566842295244, 1.45088280192396], atol=1e-8)
        np.testing.assert_allclose(
            R.Q, [[1.8706211229807, -0.0799254683087663], [-0.0799254683087663, 1.66541822689561]], atol=1e-8
        )
        plane = hyperplane([1.0, 1.0], 3.5)
        S = self.E1.intersect(plane)
        np.testing.assert_allclose(S.q, [1.3125, 2.1875], atol=1e-12)
        # a halfspace: the cap holds the points of the ellipsoid in it, the inner one lies in both
        half = cora.sets.Polytope(np.array([[1.0, 1.0]]), np.array([3.5]))
        points = self.E1.rand_point(2000, rng=cora.Rng(5))
        # the points of the ellipsoid in the halfspace
        points = points[points.sum(axis=1) <= 3.5]
        self.assertTrue(np.all(self.E1.intersect(half).contains(points, tol=1e-8)))
        # the inner approximation lies in the ellipsoid and in the halfspace
        inner = self.E1.intersect(half, "inner")
        inner_points = inner.rand_point(200, "extreme", rng=cora.Rng(6))
        self.assertTrue(np.all(self.E1.contains(inner_points, tol=1e-8)))
        self.assertTrue(np.all(inner_points.sum(axis=1) <= 3.5 + 1e-8))
        both = self.E1.intersect(self.E2, "inner")
        self.assertTrue(self.E1.contains(both, tol=1e-9) and self.E2.contains(both, tol=1e-9))

    def test_distance_containment_and_intersection_test(self):
        # the distances: to an ellipsoid (CORA's values), a hyperplane and a polytope
        ball = ellipsoid(np.eye(2), [5.0, 0.0])
        self.assertAlmostEqual(self.E1.distance(ball), 7.27635437338086, places=4)
        self.assertAlmostEqual(ball.distance(self.E1), 4.26780104401155, places=4)
        # the hyperplane and the triangle
        plane = hyperplane([1.0, 2.0], 10.0)
        self.assertAlmostEqual(self.E1.distance(plane), 0.447213595499958, places=10)
        triangle = cora.sets.Polytope(
            np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 1.0]]), np.array([-3.0, -3.0, 10.0])
        )
        self.assertAlmostEqual(self.E1.distance(triangle), 1.0 / 7.0, places=4)
        # an ellipsoid in an ellipsoid, and two that meet or not
        big = ellipsoid(4 * np.eye(2))
        self.assertTrue(big.contains(ellipsoid(np.eye(2), [0.5, 0.0])))
        self.assertFalse(big.contains(ellipsoid(np.eye(2), [2.0, 0.0])))
        self.assertTrue(self.E1.is_intersecting(self.E2))
        self.assertFalse(self.E1.is_intersecting(ball))

    def test_directions(self):
        # the lplus ellipsoid touches the sum in its direction
        L = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        sums = cora.sets.Ellipsoid.lplus([self.E1, self.E2], L, "outer")
        self.assertEqual(len(sums), 3)
        d = np.array([1.0, 1.0])
        self.assertAlmostEqual(
            sums[2].support_function(d),
            self.E1.support_function(d) + self.E2.support_function(d),
            places=9,
        )
        # the sum by directions holds the sums of points
        enclosure = self.E1.plus(self.E2, "outer", L)
        sums_of_points = self.E1.rand_point(50, "extreme") + self.E2.rand_point(50, "extreme")
        self.assertTrue(np.all(enclosure.contains(sums_of_points, tol=1e-6)))
        # the difference by four directions: CORA's values
        A = ellipsoid([[4.0, 1.0], [1.0, 3.0]], [1.0, 1.0])
        B = ellipsoid([[1.0, 0.0], [0.0, 0.5]])
        L2 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
        np.testing.assert_allclose(
            A.mink_diff(B, "outer", L2).Q,
            [[1.09641209282398, 0.565321623690037], [0.565321623690037, 1.05700557950443]],
            atol=1e-8,
        )
        np.testing.assert_allclose(A.mink_diff(B, "inner", L2).Q, [[1.0, 0.5], [0.5, 1.0]], atol=1e-8)
        self.assertEqual(len(A.lmink_diff(B, L2, "outer")), 4)
        np.testing.assert_allclose(A.mink_diff(B).Q, A.mink_diff(B, "outer", L2).Q, atol=1e-8)

    def test_boundary_and_conversions(self):
        # the boundary points have the ellipsoid norm 1
        Y, L = self.E1.boundary(40)
        self.assertEqual(Y.shape, (40, 2))
        norm = np.sqrt(np.einsum("ij,jk,ik->i", Y - self.E1.q, np.linalg.inv(self.E1.Q), Y - self.E1.q))
        np.testing.assert_allclose(norm, 1.0, atol=1e-8)
        # the polygon lies in the ellipsoid
        pgon = self.E1.polygon(100)
        self.assertGreaterEqual(pgon.num_pieces, 1)
        self.assertTrue(np.all(self.E1.contains(pgon.vertices(), tol=1e-6)))
        self.assertGreaterEqual(cora.sets.Polygon(self.E1, 50).num_pieces, 1)
        # the other sets of the ellipsoid
        level_set = self.E1.level_set()
        self.assertTrue(level_set.contains(self.E1.q))
        self.assertFalse(level_set.contains(self.E1.q + np.array([10.0, 0.0])))
        cpz = self.E1.con_poly_zono()
        self.assertEqual(cpz.dim, 2)
        pz = self.E1.poly_zonotope()
        self.assertEqual(pz.dim, 2)
        self.assertEqual(cora.sets.PolyZonotope(self.E1).dim, 2)
        self.assertEqual(cora.sets.ConPolyZono(self.E1).dim, 2)
        self.assertEqual(cora.sets.LevelSet(self.E1).dim, 2)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def hyperplane(a, b):
    """The hyperplane a'x = b as a polytope with one equality and no inequality."""
    return cora.sets.Polytope(np.zeros((0, 2)), np.zeros(0), np.array([a]), np.array([b]))


def ellipsoid(Q, q=None):
    """The ellipsoid of Q around q (the constructor takes the center first), or around 0."""
    if q is None:
        return cora.sets.Ellipsoid(np.array(Q, dtype=float))
    return cora.sets.Ellipsoid(np.array(q, dtype=float), np.array(Q, dtype=float))


# ===========================================  MAIN  =========================================== #


if __name__ == "__main__":
    unittest.main()

# ---------------------------------------  END OF CODE  ---------------------------------------- #

# ----------------------------------------  END OF CODE  ----------------------------------------- #
