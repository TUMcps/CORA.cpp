"""test_ellipsoid - the Ellipsoid class in Python: constructors, queries and set operations.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       04-November-2026
# Last update:   19-November-2026
# Reviewed:      ---

# CORA authors: Adrian Kulmburg, Mark Wetzlinger, Matthias Althoff, Niklas Kochdumper,
#               Victor Gassmann
# CORA: contSet/@ellipsoid/and_.m
# CORA: contSet/@ellipsoid/cartProd_.m
# CORA: contSet/@ellipsoid/center.m
# CORA: contSet/@ellipsoid/contains_.m
# CORA: contSet/@ellipsoid/display.m
# CORA: contSet/@ellipsoid/ellipsoid.m
# CORA: contSet/@ellipsoid/ellipsoidNorm.m
# CORA: contSet/@ellipsoid/empty.m
# CORA: contSet/@ellipsoid/enclose.m
# CORA: contSet/@ellipsoid/enclosePoints.m
# CORA: contSet/@ellipsoid/generators.m
# CORA: contSet/@ellipsoid/intersectStrip.m
# CORA: contSet/@ellipsoid/interval.m
# CORA: contSet/@ellipsoid/isBadDir.m
# CORA: contSet/@ellipsoid/isBigger.m
# CORA: contSet/@ellipsoid/isBounded.m
# CORA: contSet/@ellipsoid/isFullDim.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Ellipsoid(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_the_constructor(self):
        E = ellipsoid([[4.0, 0.0], [0.0, 1.0]], [1.0, 2.0])
        self.assertEqual(E.dim, 2)
        self.assertEqual(E.class_name, "Ellipsoid")
        np.testing.assert_array_equal(E.Q, [[4.0, 0.0], [0.0, 1.0]])
        np.testing.assert_array_equal(E.q, [1.0, 2.0])
        np.testing.assert_array_equal(ellipsoid([[1.0]]).q, [0.0])
        self.assertEqual(ellipsoid([[1.0]], tol=1e-6).tol, 1e-6)
        self.assertEqual(ellipsoid([[1.0]]).tol, cora.default_tol())
        self.assertTrue(repr(E).startswith("<Ellipsoid (dimension "))
        for Q, q in [([[1.0, 2.0, 3.0], [0.0, 1.0, 1.0]], None), ([[1.0, 0.5], [0.0, 1.0]], None),
                     ([[1.0, 0.0], [0.0, -1.0]], None), ([[1.0, 0.0], [0.0, 1.0]], [0.0])]:
            with self.assertRaises(cora.errors.WrongInputInConstructor):
                ellipsoid(Q, q)
        with self.assertRaises(cora.errors.WrongValue):
            ellipsoid([[1.0]], tol=-1.0)
        with cora.checks(False):
            # the checks off keep the matrix
            np.testing.assert_array_equal(ellipsoid([[1.0, 0.5], [0.0, 1.0]]).Q, [[1.0, 0.5], [0.0, 1.0]])

    def test_empty_bounded_and_full_dim(self):
        # the empty ellipsoid is flagged and keeps its shapes
        E = cora.sets.Ellipsoid.empty(3)
        self.assertEqual(E.dim, 3)
        self.assertTrue(E.is_empty())
        self.assertEqual(E.Q.shape, (3, 3))
        self.assertEqual(E.q.shape, (3,))
        self.assertTrue(E.is_bounded())
        self.assertFalse(E.is_full_dim())
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.Ellipsoid.empty(-1)
        self.assertTrue(ellipsoid([[4.0, 0.0], [0.0, 1.0]]).is_full_dim())
        self.assertFalse(ellipsoid([[1.0, 0.0], [0.0, 0.0]]).is_full_dim())
        thin = [[1.0, 0.0], [0.0, 1e-8]]
        self.assertTrue(ellipsoid(thin).is_full_dim())
        self.assertFalse(ellipsoid(thin, tol=1e-6).is_full_dim())
        self.assertFalse(ellipsoid(thin).is_full_dim(tol=1e-6))
        with self.assertRaises(cora.errors.WrongValue):
            ellipsoid(thin).is_full_dim(tol=-1.0)

    def test_center_interval_and_generators(self):
        # center, interval and generators
        E = ellipsoid([[4.0, 1.0], [1.0, 1.0]], [1.0, 2.0])
        np.testing.assert_array_equal(E.center, [1.0, 2.0])
        box = E.interval()
        np.testing.assert_array_equal(box.inf, [-1.0, 1.0])
        np.testing.assert_array_equal(box.sup, [3.0, 3.0])
        G = E.generators()
        np.testing.assert_allclose(G.T @ G, E.Q, atol=1e-12)
        self.assertEqual(cora.sets.Ellipsoid.empty(2).generators().shape, (0, 2))
        rng = np.random.default_rng(1)
        for k in range(5):
            F = random_ellipsoid(rng, 3, 2 if k == 4 else None)
            B = boundary_points(F, rng, 20)
            box = F.interval()
            self.assertTrue(np.all(B >= box.inf - 1e-12) and np.all(B <= box.sup + 1e-12))
            np.testing.assert_allclose(F.generators().T @ F.generators(), F.Q, atol=1e-10)

    def test_ellipsoid_norm(self):
        E = ellipsoid([[4.0, 0.0], [0.0, 1.0]])
        np.testing.assert_allclose(E.ellipsoid_norm([2.0, 0.0]), 1.0, atol=1e-12)
        np.testing.assert_allclose(E.ellipsoid_norm([2.0, 3.0]), np.sqrt(10.0), atol=1e-12)
        segment = ellipsoid([[1.0, 0.0], [0.0, 0.0]])
        # the ellipsoid norm of a degenerate set
        np.testing.assert_allclose(segment.ellipsoid_norm([2.0, 1e-12]), 2.0, atol=1e-12)
        self.assertEqual(segment.ellipsoid_norm([0.0, 1.0]), np.inf)
        with self.assertRaises(cora.errors.WrongValue):
            E.ellipsoid_norm([1.0])
        with self.assertRaises(cora.errors.EmptySet):
            cora.sets.Ellipsoid.empty(2).ellipsoid_norm([0.0, 0.0])
        rng = np.random.default_rng(2)
        for k in range(4):
            F = random_ellipsoid(rng, 3, 2 if k == 3 else None)
            for p in boundary_points(F, rng, 5):
                np.testing.assert_allclose(F.ellipsoid_norm(p - F.q), 1.0, atol=1e-8)

    def test_is_bigger_and_is_bad_dir(self):
        Q = np.diag([4.0, 4.0])
        E = ellipsoid(Q)
        self.assertTrue(E.is_bigger(ellipsoid(Q * 0.25)))
        self.assertFalse(ellipsoid(Q * 0.25).is_bigger(E))
        self.assertFalse(E.is_bigger(ellipsoid(np.diag([5.0, 1.0]))))
        self.assertFalse(ellipsoid([[1.0]]).is_bigger(ellipsoid([[4.0]])))  # CORA says true
        segment = ellipsoid([[1.0, 0.0], [0.0, 0.0]])
        self.assertTrue(segment.is_bigger(ellipsoid([[0.25, 0.0], [0.0, 0.0]])))
        self.assertFalse(segment.is_bigger(E))
        with self.assertRaises(cora.errors.DimensionMismatch):
            E.is_bigger(ellipsoid([[1.0]]))
        with self.assertRaises(cora.errors.EmptySet):
            E.is_bigger(cora.sets.Ellipsoid.empty(2))
        E1, E2 = ellipsoid(np.eye(2)), ellipsoid(np.diag([0.25, 1.0]))
        self.assertEqual(list(E1.is_bad_dir(E2, np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))),
                         [True, False, True])
        rng = np.random.default_rng(3)
        F = random_ellipsoid(rng, 3)
        L = rng.standard_normal((3, 6)).T
        self.assertTrue(all(F.is_bad_dir(ellipsoid(4.0 * F.Q), L)))
        self.assertFalse(any(F.is_bad_dir(ellipsoid(0.25 * F.Q), L)))
        with self.assertRaises(cora.errors.WrongValue):
            E1.is_bad_dir(E2, np.ones((1, 3)))

    def test_enclose_points(self):
        segment = cora.sets.Ellipsoid.enclose_points(np.array([[1.0, 0.0], [3.0, 0.0]]))
        np.testing.assert_allclose(segment.q, [2.0, 0.0], atol=1e-12)
        # enclosing points
        self.assertFalse(segment.is_full_dim())
        point = cora.sets.Ellipsoid.enclose_points(np.array([[2.0, 3.0], [2.0, 3.0]]))
        np.testing.assert_array_equal(point.q, [2.0, 3.0])
        np.testing.assert_array_equal(point.Q, np.zeros((2, 2)))
        line = cora.sets.Ellipsoid.enclose_points(np.array([[1.0], [2.0], [7.0]]))
        np.testing.assert_allclose([line.q[0], line.Q[0, 0]], [4.0, 9.0], atol=1e-12)
        rng = np.random.default_rng(4)
        for count in (2, 3, 5, 40):
            P = rng.standard_normal((4, count)).T
            E = cora.sets.Ellipsoid.enclose_points(P)
            self.assertTrue(np.all(E.ellipsoid_norm(P - E.q) <= 1 + 1e-9))
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.Ellipsoid.enclose_points(np.zeros((0, 2)))
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.Ellipsoid.enclose_points(np.ones((3, 2)), method="mean")
        # the ellipsoid of least volume: the circle around a square, never larger than "cov"
        square = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
        least = cora.sets.Ellipsoid.enclose_points(square, method="min-vol")
        np.testing.assert_allclose(least.Q, 2 * np.eye(2), atol=1e-6)
        P = rng.standard_normal((9, 3))
        least = cora.sets.Ellipsoid.enclose_points(P, method="min-vol")
        self.assertTrue(np.all(least.ellipsoid_norm(P - least.q) <= 1 + 1e-9))
        self.assertLessEqual(least.volume(), cora.sets.Ellipsoid.enclose_points(P).volume())

    def test_intersect_strip(self):
        E = ellipsoid([[1.0]])
        C, y = np.array([[1.0]]), np.array([2.0])
        # the strip intersection of an ellipsoid
        R, sigma_sq = E.intersect_strip(C, 3.0, y)
        self.assertAlmostEqual(sigma_sq, (1 + 2e-4) ** 2, places=12)
        self.assertTrue(all(R.ellipsoid_norm(np.array([p]) - R.q) <= 1 + 1e-12 for p in (-1.0, 1.0)))
        same, level = E.intersect_strip(C, 3.0, np.array([0.0]), 0.25)
        np.testing.assert_array_equal(same.Q, E.Q)
        self.assertEqual(level, 0.25)
        sys = {"V": np.array([[1.0]]), "bar_V": np.array([[1.0]])}
        L, sigma_liu = E.intersect_strip(C, sys, np.array([0.5]), 1.0, method="Liu2016")
        self.assertAlmostEqual(sigma_liu, 15.0 / 16.0, places=12)
        np.testing.assert_allclose([L.Q[0, 0], L.q[0]], [15.0 / 16.0, 0.25], atol=1e-12)
        # without a level E counts as it stands (CORA's default 0 gives the empty set here)
        L, _ = E.intersect_strip(C, sys, np.array([1.5]), method="Liu2016")
        self.assertTrue(all(L.ellipsoid_norm(np.array([p]) - L.q) <= 1 + 1e-12 for p in (0.5, 1.0)))
        with self.assertRaises(cora.errors.WrongValue):
            E.intersect_strip(C, 3.0, y, method="Liu2016")
        with self.assertRaises(cora.errors.WrongValue):
            E.intersect_strip(C, sys, y, method="Gollamudi1996")
        with self.assertRaises(cora.errors.WrongFieldValue):
            E.intersect_strip(C, {"V": np.array([[1.0]])}, y)
        with self.assertRaises(cora.errors.DegenerateSet):
            ellipsoid([[0.0]]).intersect_strip(C, 3.0, y)
        # the points of E in the strip are in the result
        rng = np.random.default_rng(5)
        F = random_ellipsoid(rng, 3)
        C3 = rng.standard_normal((2, 3))
        y3 = C3 @ F.q + 0.45 * rng.standard_normal(2)
        P = F.q + (rng.standard_normal((3, 2000)) * 0.3).T @ F.generators()
        P = P[F.ellipsoid_norm(P - F.q) <= 1]
        P = P[np.linalg.norm(P @ C3.T - y3, axis=1) <= 0.3]
        R3, _ = F.intersect_strip(C3, 0.3, y3)
        self.assertTrue(np.all(R3.ellipsoid_norm(P - R3.q) <= 1 + 1e-9))

    def test_intersect_cart_prod_contains_and_enclose(self):
        E = ellipsoid([[4.0, 0.0], [0.0, 1.0]], [1.0, 2.0])
        inside = E.intersect(np.array([2.0, 2.5]))
        np.testing.assert_array_equal(inside.q, [2.0, 2.5])
        np.testing.assert_array_equal(inside.Q, np.zeros((2, 2)))
        self.assertTrue(E.intersect(np.array([5.0, 2.0])).is_empty())
        point = ellipsoid(np.zeros((2, 2)), [1.0, 2.5])
        np.testing.assert_array_equal(E.intersect(point).q, [1.0, 2.5])
        self.assertEqual((E & point).Q.shape, (2, 2))
        # two ellipsoids: the inner approximation lies in both; they do not meet, or only touch
        ball = ellipsoid(np.eye(2), [2.0, 2.0])
        inner = E.intersect(ball, "inner")
        self.assertTrue(E.contains(inner, tol=1e-9) and ball.contains(inner, tol=1e-9))
        self.assertTrue(E.contains(E.intersect([ball, E], "inner"), tol=1e-9))
        self.assertTrue(E.intersect(ellipsoid(0.5 * np.eye(2)), "inner").is_empty())
        with self.assertRaises(cora.errors.SolverIssue):
            E.intersect(ellipsoid(np.eye(2), [4.0, 2.0]), "inner")
        self.assertTrue(E.intersect(ellipsoid(np.eye(2))).is_empty())
        self.assertFalse(E.intersect(ellipsoid(np.eye(2), [1.0, 2.0])).is_empty())
        # intersection and Cartesian product
        with self.assertRaises(cora.errors.WrongValue):
            E.intersect(E, method="exact")
        one = ellipsoid([[4.0]], [1.0])
        product = one.cart_prod(np.array([5.0, 6.0]))
        np.testing.assert_array_equal(product.q, [1.0, 5.0, 6.0])
        np.testing.assert_array_equal(product.Q, np.diag([4.0, 0.0, 0.0]))
        both = one.cart_prod(ellipsoid([[1.0]]))
        np.testing.assert_allclose(both.Q, np.diag([8.0, 2.0]), atol=1e-12)
        np.testing.assert_allclose(both.q, [1.0, 0.0], atol=1e-12)
        for method in ("inner", "exact"):
            with self.assertRaises(cora.errors.NotSupported):
                one.cart_prod(one, method=method)
        self.assertEqual(cora.sets.cart_prod(one, one).dim, 2)
        self.assertTrue(np.all(E.contains(np.array([3.0, 2.0]))))
        self.assertTrue(np.array([1.0, 2.0]) in E)
        self.assertFalse(np.all(E.contains(np.array([3.0, 3.0]))))
        inner = cora.sets.Zonotope(np.array([1.0, 2.0]), np.array([[1.0, 0.0], [0.0, 0.5]]))
        outer = cora.sets.Zonotope(np.array([1.0, 2.0]), np.array([[2.5, 0.0], [0.0, 0.0]]))
        self.assertTrue(np.all(E.contains(inner)))
        self.assertFalse(np.all(E.contains(outer)))
        # containment of sets and points
        self.assertTrue(np.all(cora.sets.contains(E, inner)))
        self.assertTrue(np.all(E.contains(cora.sets.Interval(np.array([0.0, 1.5]), np.array([2.0, 2.5])))))
        self.assertTrue(np.all(point.contains(ellipsoid(np.zeros((2, 2)), [1.0, 2.5]))))
        self.assertTrue(np.all(E.contains(inner, method="approx")))
        self.assertFalse(np.all(E.contains(outer, method="approx")))
        # an ellipsoid in an ellipsoid (the scaling of the quadratic program)
        self.assertTrue(np.all(E.contains(ellipsoid(0.25 * np.eye(2), [1.0, 2.0]))))
        self.assertFalse(np.all(E.contains(ellipsoid(0.25 * np.eye(2)))))
        # the enclosure of two, the second also as an image
        self.assertTrue(E.enclose(ball).contains(ball, tol=1e-9))
        self.assertTrue(E.enclose(2.0 * np.eye(2), ball).contains(ball.linear_map(2.0 * np.eye(2)), tol=1e-9))
        with self.assertRaises(cora.errors.EmptySet):
            E.enclose(cora.sets.Ellipsoid.empty(2))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def ellipsoid(Q, q=None, tol=None):
    """The ellipsoid of Q and q (the constructor takes the center first), or of Q around 0."""
    if q is None:
        return cora.sets.Ellipsoid(np.array(Q, dtype=float), tol=tol)
    return cora.sets.Ellipsoid(np.array(q, dtype=float), np.array(Q, dtype=float), tol)


def random_ellipsoid(rng, n, rank=None):
    """Q = A A' (+ I/2 if full rank) and a normal center."""
    A = rng.standard_normal((n, n if rank is None else rank))
    Q = A @ A.T + (0.5 * np.eye(n) if rank is None else 0.0)
    return cora.sets.Ellipsoid(rng.standard_normal(n), 0.5 * (Q + Q.T))


def boundary_points(E, rng, count):
    """Points q + u G of the boundary, one per row, G (rows) without the generators of rounding size."""
    G = E.generators()
    G = G[np.linalg.norm(G, axis=1) > 1e-6]
    U = rng.standard_normal((G.shape[0], count))
    return E.q + (U / np.linalg.norm(U, axis=0)).T @ G


# ===========================================  MAIN  =========================================== #


if __name__ == "__main__":
    unittest.main()

# ---------------------------------------  END OF CODE  ---------------------------------------- #

# ----------------------------------------  END OF CODE  ----------------------------------------- #
