"""test_ellipsoid_operations - the Ellipsoid operations in Python: maps, sums, conversions, samples
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       06-November-2026
# Last update:   19-November-2026
# Reviewed:      ---

# CORA authors: Victor Gassmann, Mark Wetzlinger
# CORA: contSet/@ellipsoid/supportFunc_.m
# CORA: contSet/@ellipsoid/mtimes.m
# CORA: contSet/@ellipsoid/plus.m
# CORA: contSet/@ellipsoid/project.m
# CORA: contSet/@ellipsoid/lift_.m
# CORA: contSet/@ellipsoid/isIntersecting_.m
# CORA: contSet/@ellipsoid/isequal.m
# CORA: contSet/@ellipsoid/minkDiff.m
# CORA: contSet/@ellipsoid/norm_.m
# CORA: contSet/@ellipsoid/origin.m
# CORA: contSet/@ellipsoid/radius.m
# CORA: contSet/@ellipsoid/reduce.m
# CORA: contSet/@ellipsoid/vertices_.m
# CORA: contSet/@ellipsoid/volume_.m
# CORA: contSet/@ellipsoid/convHull_.m
# CORA: contSet/@ellipsoid/or.m
# CORA: contSet/@ellipsoid/zonotope.m
# CORA: contSet/@ellipsoid/distance.m
# CORA: contSet/@ellipsoid/dim.m
# CORA: contSet/@ellipsoid/generateRandom.m
# CORA: contSet/@ellipsoid/randPoint_.m
# CORA: contSet/@ellipsoid/isnan.m
# CORA: contSet/@ellipsoid/plot3D.m
# CORA: contSet/@interval/ellipsoid.m
# CORA: contSet/@zonotope/ellipsoid.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Operations(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.E = ellipsoid([[4.0, 0.0], [0.0, 1.0]], [1.0, 2.0])

    def test_support_function_semi_axes_volume_norm(self):
        # the support function along the axes and a diagonal
        self.assertAlmostEqual(self.E.support_function(np.array([1.0, 0.0])), 3.0)
        self.assertAlmostEqual(self.E.support_function(np.array([1.0, 1.0])), 3.0 + np.sqrt(5.0))
        np.testing.assert_allclose(self.E.semi_axes(2), [2.0, 1.0])
        self.assertAlmostEqual(self.E.ball_radius(), 2.0)
        self.assertAlmostEqual(self.E.volume(), 2 * np.pi)
        self.assertAlmostEqual(ellipsoid([[4.0, 0.0], [0.0, 1.0]]).norm(), 2.0)
        with self.assertRaises(cora.errors.NotSupported):
            self.E.norm()
        self.assertFalse(self.E.isnan())
        self.assertEqual(self.E.dim, 2)
        np.testing.assert_array_equal(self.E.reduce(2).Q, self.E.Q)
        np.testing.assert_array_equal(cora.sets.Ellipsoid.origin(3).Q, np.zeros((3, 3)))
        with self.assertRaises(cora.errors.WrongValue):
            self.E.semi_axes(3)

    def test_maps(self):
        # a row map, a projection and a permutation
        R = self.E.linear_map(np.array([[1.0, 2.0]]))
        np.testing.assert_allclose(R.Q, [[8.0]])
        np.testing.assert_allclose(R.q, [5.0])
        np.testing.assert_allclose((np.array([[1.0, 2.0]]) @ self.E).Q, [[8.0]])
        S = self.E.project([1, 0])
        np.testing.assert_allclose(S.Q, [[1, 0], [0, 4]])
        np.testing.assert_array_equal(S.q, [2, 1])
        L = ellipsoid(np.diag([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]).lift(3, [1, 2, 0])
        np.testing.assert_array_equal(L.q, [3, 1, 2])
        with self.assertRaises(cora.errors.WrongValue):
            self.E.project([2])
        rng = np.random.default_rng(13)
        F = random_ellipsoid(rng, 3)
        M = rng.standard_normal((2, 3))
        self.assertTrue(np.all(F.linear_map(M).contains(boundary_points(F, rng, 20) @ M.T, tol=1e-6)))

    def test_sums_and_hulls(self):
        # a vector shifts, two ellipsoids add by the enclosure of Halder
        np.testing.assert_array_equal((self.E + np.array([1.0, 1.0])).q, [2, 3])
        np.testing.assert_array_equal((np.array([1.0, 1.0]) + self.E).q, [2, 3])
        A, B = ellipsoid(np.eye(2), [1.0, 0.0]), ellipsoid(4 * np.eye(2), [0.0, 1.0])
        np.testing.assert_allclose(A.plus(B).Q, 9 * np.eye(2), atol=1e-9)
        np.testing.assert_allclose((A + B).q, [1, 1])
        # the least ellipsoid of the family of sums, also of flat ellipsoids and of a list
        np.testing.assert_allclose(A.plus(B, method="outer").Q, 9 * np.eye(2), atol=1e-6)
        x, y = ellipsoid([[1.0, 0.0], [0.0, 0.0]]), ellipsoid([[0.0, 0.0], [0.0, 4.0]])
        np.testing.assert_allclose(x.plus(y, method="outer").Q, np.diag([2.0, 8.0]), atol=1e-6)
        np.testing.assert_allclose(A.plus([B, B]).Q, 25 * np.eye(2), atol=1e-8)
        np.testing.assert_allclose(A.plus([B, B], method="outer").Q, 25 * np.eye(2), atol=1e-5)
        with self.assertRaises(cora.errors.NoExactAlg):
            A.plus(B, method="inner")
        # the difference with a vector and with a point
        np.testing.assert_array_equal(self.E.mink_diff(np.array([1.0, 1.0])).q, [0, 1])
        self.assertEqual(self.E.mink_diff(ellipsoid(np.zeros((2, 2)), [1.0, 1.0])).q.tolist(), [0.0, 1.0])
        # unions and equality
        small = ellipsoid(0.01 * np.eye(2), [1.0, 2.0])
        self.assertTrue(self.E.unite(ellipsoid(np.zeros((2, 2)), [1.0, 2.0])).isequal(self.E))
        self.assertTrue(self.E.convex_hull(ellipsoid(np.zeros((2, 2)), [1.0, 2.0])).isequal(self.E))
        # two unit circles at (+-1, 0), a point, a polytope and a list
        right, left = ellipsoid(np.eye(2), [1.0, 0.0]), ellipsoid(np.eye(2), [-1.0, 0.0])
        np.testing.assert_allclose(right.unite(left).Q, np.diag([4.5, 1.5]), atol=1e-5)
        np.testing.assert_allclose(right.convex_hull(left).Q, np.diag([4.5, 1.5]), atol=1e-5)
        self.assertTrue(np.all(right.unite(np.array([0.0, 3.0])).contains(np.array([0.0, 3.0]))))
        corners = np.array([[2.0, 0.0], [3.0, 0.0], [2.0, 1.0]])
        P = cora.sets.Polytope(corners)
        self.assertTrue(np.all(right.unite(P).contains(corners, tol=1e-8)))
        both = right.unite([left, P, np.array([0.0, 3.0])])
        self.assertTrue(both.contains(left, tol=1e-9) and both.contains(right, tol=1e-9))
        self.assertTrue(np.all(both.contains(np.array([0.0, 3.0]), tol=1e-9)))
        self.assertTrue(self.E.isequal(ellipsoid([[4.0, 0.0], [0.0, 1.0]], [1.0, 2.0])))
        self.assertFalse(self.E.isequal(small))
        # the sum holds the sums of points of the summands
        rng = np.random.default_rng(17)
        F, G = random_ellipsoid(rng, 3), random_ellipsoid(rng, 3)
        sums = boundary_points(F, rng, 20) + boundary_points(G, rng, 20)
        self.assertTrue(np.all(F.plus(G).contains(sums, tol=1e-6)))

    def test_distance_and_intersection(self):
        # -1 at the center, 0 on the boundary, positive outside
        d = self.E.distance(np.array([[1.0, 2.0], [3.0, 2.0], [1.0, 4.0]]))
        np.testing.assert_allclose(d, [-1.0, 0.0, 3.0], atol=1e-12)
        point = ellipsoid(np.zeros((2, 2)), [1.0, 3.0])
        self.assertTrue(np.all(self.E.is_intersecting(point)))
        self.assertTrue(np.all(self.E.is_intersecting(np.array([1.0, 2.0]))))
        self.assertFalse(np.all(self.E.is_intersecting(np.array([5.0, 5.0]))))
        self.assertTrue(np.all(self.E.is_intersecting(self.E)))
        self.assertFalse(np.all(self.E.is_intersecting(ellipsoid(np.eye(2), [10.0, 10.0]))))

    def test_intersection_with_zonotope_like_sets(self):
        # the approximate test: the C++ default, the registry in either order, no exact test
        Z = cora.sets.Zonotope(np.array([1.5, 1.5]), np.array([[0.5, 0.0], [0.0, 0.5]]))
        far = cora.sets.Zonotope(np.array([30.0, 0.0]), np.array([[0.5, 0.0], [0.0, 0.5]]))
        E = ellipsoid([[5.0, 7.0], [7.0, 13.0]], [1.0, 2.0])
        self.assertTrue(E.is_intersecting(Z))
        self.assertTrue(E.is_intersecting(Z, "approx"))
        self.assertFalse(E.is_intersecting(far))
        self.assertTrue(cora.sets.is_intersecting(Z, E))
        self.assertFalse(cora.sets.is_intersecting(E, far))
        with self.assertRaises(cora.errors.NoExactAlg):
            E.is_intersecting(Z, "exact")
        # the other sets of the family
        box = cora.sets.Interval(np.array([1.0, 1.0]), np.array([2.0, 2.0]))
        self.assertTrue(E.is_intersecting(box))
        self.assertTrue(E.is_intersecting(cora.sets.ConZonotope(Z)))
        self.assertTrue(E.is_intersecting(cora.sets.ZonoBundle([Z])))
        self.assertTrue(E.is_intersecting(cora.sets.PolyZonotope(Z)))
        self.assertFalse(E.is_intersecting(cora.sets.PolyZonotope(far)))
        # a zonotope around a sampled point of the ellipsoid meets it
        rng = np.random.default_rng(23)
        for n in (3, 6):
            F = random_ellipsoid(rng, n)
            s = F.rand_point(1).reshape(n)
            around = cora.sets.Zonotope(s, 0.1 * rng.standard_normal((n, n)))
            self.assertTrue(F.is_intersecting(around))

    def test_conversions_and_samples(self):
        # the parallelotope around the ellipsoid, and the norm modes
        Z = self.E.zonotope()
        np.testing.assert_allclose(Z.generators, [[2, 0], [0, 1]], atol=1e-12)
        rng = np.random.default_rng(19)
        F = random_ellipsoid(rng, 3)
        self.assertTrue(np.all(F.zonotope().contains(boundary_points(F, rng, 10), tol=1e-8)))
        self.assertTrue(np.all(F.zonotope("outer:norm", 7).contains(boundary_points(F, rng, 10), tol=1e-8)))
        for method in ("inner:norm", "inner:norm_bnd"):
            corners = F.zonotope(method, 7).rand_point(20, "extreme")
            self.assertTrue(np.all(F.contains(corners, tol=1e-8)))
        with self.assertRaises(cora.errors.NotSupported):
            F.zonotope("outer:norm_bnd", 7)
        # random points, conversions
        points = F.rand_point(20, rng=cora.Rng(7))
        self.assertTrue(np.all(F.contains(points, tol=1e-6)))
        self.assertTrue(np.all(F.contains(F.rand_point(20, "extreme", rng=cora.Rng(8)), tol=1e-6)))
        # the ellipsoids of an interval and of a zonotope
        box = cora.sets.Interval(np.array([0.0, 0.0]), np.array([2.0, 1.0]))
        np.testing.assert_allclose(cora.sets.Ellipsoid(box).Q, 2 * np.diag([1.0, 0.25]), atol=1e-12)
        np.testing.assert_allclose(cora.sets.Ellipsoid(box).q, [1.0, 0.5])
        square = cora.sets.Zonotope(np.array([1.0, 2.0]), np.array([[1.0, 0.0], [0.0, 2.0]]))
        np.testing.assert_allclose(cora.sets.Ellipsoid(square).Q, 2 * np.diag([1.0, 4.0]))
        np.testing.assert_allclose(cora.sets.Ellipsoid(square, "inner:norm").Q, np.diag([1.0, 4.0]))
        # the ellipsoids of least and greatest volume of a zonotope with more generators
        many = cora.sets.Zonotope(np.zeros(2), rng.standard_normal((4, 2)))
        outer = cora.sets.Ellipsoid(many, "outer:exact")
        inner = cora.sets.Ellipsoid(many, "inner:exact")
        self.assertTrue(outer.contains(many, tol=1e-8))
        self.assertTrue(np.all(many.contains(inner.rand_point(50, "extreme"), tol=1e-8)))
        bound = cora.sets.Ellipsoid(many)
        self.assertTrue(bound.contains(many, tol=1e-8))
        self.assertLessEqual(outer.volume(), bound.volume() * (1 + 1e-6))
        # the circumscribed outline, the corners of a zonotope around a ball and a random ellipsoid
        outline = np.asarray(ellipsoid([[4.0, 0.0], [0.0, 1.0]]).vertices())
        self.assertEqual(outline.shape, (256, 2))
        self.assertGreaterEqual(outline[:, 0].max(), 2.0)
        self.assertEqual(np.asarray(ellipsoid(np.eye(3)).vertices()).shape, (382, 3))
        R = cora.sets.Ellipsoid.generate_random(
            cora.Rng(23), dimension=4, center=np.array([1.0, 2.0, 3.0, 4.0])
        )
        np.testing.assert_array_equal(R.q, [1, 2, 3, 4])
        flat = cora.sets.Ellipsoid.generate_random(cora.Rng(29), dimension=4, is_degenerate=True)
        self.assertFalse(flat.is_full_dim())

    def test_ellipsoid_of_a_box_and_a_zonotope(self):
        # n diag(r^2) for an interval and n G' G for independent generators; the constructors agree
        I = cora.sets.Interval(np.array([0.0, 0.0]), np.array([2.0, 1.0]))
        E = I.ellipsoid()
        np.testing.assert_allclose(E.Q, [[2.0, 0.0], [0.0, 0.5]])
        np.testing.assert_array_equal(E.q, [1.0, 0.5])
        self.assertTrue(cora.sets.Ellipsoid(I).isequal(E))
        self.assertTrue(E.contains(I))
        Z = cora.sets.Zonotope(np.array([1.0, 2.0]), np.array([[1.0, 0.0], [0.0, 2.0]]))
        np.testing.assert_allclose(Z.ellipsoid().Q, [[2.0, 0.0], [0.0, 8.0]])
        np.testing.assert_allclose(Z.ellipsoid("inner:norm").Q, [[1.0, 0.0], [0.0, 4.0]])
        self.assertTrue(cora.sets.Ellipsoid(Z).isequal(Z.ellipsoid()))
        np.testing.assert_allclose(I.ellipsoid("inner").Q, np.diag([1.0, 0.25]))
        flat = cora.sets.Interval(np.array([0.0, 1.0]), np.array([2.0, 1.0]))
        np.testing.assert_allclose(flat.ellipsoid().Q, np.diag([1.0, 0.0]))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def ellipsoid(Q, q=None, tol=None):
    """The ellipsoid of Q and q (the constructor takes the center first), or of Q around 0."""
    if q is None:
        return cora.sets.Ellipsoid(np.array(Q, dtype=float), tol=tol)
    return cora.sets.Ellipsoid(np.array(q, dtype=float), np.array(Q, dtype=float), tol)


def random_ellipsoid(rng, n):
    """Q = A A' + I/2 and a normal center."""
    A = rng.standard_normal((n, n))
    Q = A @ A.T + 0.5 * np.eye(n)
    return cora.sets.Ellipsoid(rng.standard_normal(n), 0.5 * (Q + Q.T))


def boundary_points(E, rng, count):
    """Points q + u G of the boundary, one per row."""
    G = E.generators()
    U = rng.standard_normal((G.shape[0], count))
    return E.q + (U / np.linalg.norm(U, axis=0)).T @ G


# ===========================================  MAIN  =========================================== #


if __name__ == "__main__":
    unittest.main()

# ---------------------------------------  END OF CODE  ---------------------------------------- #

# ----------------------------------------  END OF CODE  ----------------------------------------- #
