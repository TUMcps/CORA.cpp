"""test_polytope - the Polytope class in Python: constructors, queries and set operations"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
# Written:       04-November-2026
# Last update:   01-January-2027
# Reviewed:      ---

# CORA authors: Mark Wetzlinger, Viktor Kotsev, Niklas Kochdumper, Tobias Ladner, Adrian Kulmburg,
#               Matthias Althoff, Victor Gassmann
# CORA: contSet/@polytope/Inf.m
# CORA: contSet/@polytope/and_.m
# CORA: contSet/@polytope/box.m
# CORA: contSet/@polytope/cartProd_.m
# CORA: contSet/@polytope/center.m
# CORA: contSet/@polytope/compact_.m
# CORA: contSet/@polytope/conZonotope.m
# CORA: contSet/@polytope/constraints.m
# CORA: contSet/@polytope/contains_.m
# CORA: contSet/@polytope/convHull_.m
# CORA: contSet/@polytope/display.m
# CORA: contSet/@polytope/empty.m
# CORA: contSet/@polytope/enclose.m
# CORA: contSet/@polytope/enclosePoints.m
# CORA: contSet/@polytope/hausdorffDist.m
# CORA: contSet/@polytope/interval.m
# CORA: contSet/@polytope/polytope.m
# CORA: contSet/@interval/polytope.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Polytope(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_the_constructors(self):
        H = square_halfspaces()
        self.assertEqual((H.dim, H.class_name), (2, "Polytope"))
        self.assertEqual(H.A.shape, (4, 2))
        self.assertEqual(H.b.shape, (4,))
        self.assertEqual(H.Ae.shape, (0, 2))
        V = square_vertices()
        self.assertEqual(V.V.shape, (4, 2))
        eq = cora.sets.Polytope(*SQUARE_H, np.array([[1.0, 1.0]]), np.array([1.0]))
        np.testing.assert_array_equal(eq.Ae, [[1.0, 1.0]])
        np.testing.assert_array_equal(eq.be, [1.0])
        box = cora.sets.Polytope(cora.sets.Interval(np.array([0.0, 1.0]), np.array([2.0, 3.0])))
        np.testing.assert_array_equal(box.b, [2.0, 3.0, 0.0, -1.0])
        np.testing.assert_array_equal(cora.sets.Polytope(np.array([[3.0], [1.0], [2.0]])).V, [[1.0], [3.0]])
        # the member of the interval and the constructor agree; an unbounded side gives no row
        I = cora.sets.Interval(np.array([0.0, 1.0]), np.array([2.0, 3.0]))
        self.assertTrue(I.polytope().isequal(box))
        half = cora.sets.Interval(np.array([0.0, -np.inf]), np.array([np.inf, 3.0])).polytope()
        np.testing.assert_array_equal(half.A, [[0.0, 1.0], [-1.0, 0.0]])
        np.testing.assert_array_equal(half.b, [3.0, 0.0])
        self.assertTrue(repr(H).startswith("<Polytope (dimension 2"))
        with self.assertRaises(cora.errors.SpecialError):
            _ = H.V
        # vertex polytopes have no halfspaces
        with self.assertRaises(cora.errors.SpecialError):
            _ = V.A
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            cora.sets.Polytope(EYE, np.array([1.0]))
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            cora.sets.Polytope(np.array([[0.0, np.nan]]))
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            cora.sets.Polytope(EYE, np.ones(2), np.ones((1, 2)))

    def test_empty_and_inf(self):
        E = cora.sets.Polytope.empty(2)
        self.assertEqual(E.V.shape, (0, 2))
        self.assertFalse(np.all(E.contains(np.zeros(2))))
        W = cora.sets.Polytope.inf(2)
        self.assertEqual(W.A.shape, (0, 2))
        self.assertTrue(np.all(W.contains(np.array([1e9, -1e9]))))
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.Polytope.empty(-1)

    def test_constraints_interval_box_center(self):
        A, b, Ae, be = square_vertices().constraints()
        # the halfspaces from the vertices
        self.assertEqual((A.shape, b.shape, Ae.shape, be.shape), ((4, 2), (4,), (0, 2), (0,)))
        self.assertTrue(np.all(A @ SQUARE.T <= b[:, None] + 1e-9))
        box = square_vertices().interval()
        np.testing.assert_allclose(box.inf, [0.0, 0.0])
        np.testing.assert_allclose(box.sup, [1.0, 1.0])
        # the triangle
        T = triangle()
        np.testing.assert_allclose(T.interval().sup, [2.0, 2.0], atol=1e-9)
        np.testing.assert_allclose(T.box().b, [2.0, 2.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(square_vertices().center_by("avg"), [0.5, 0.5])
        np.testing.assert_allclose(square_halfspaces().center, [0.5, 0.5], atol=1e-8)
        np.testing.assert_allclose(T.center_by("avg"), [2 / 3, 2 / 3], atol=1e-9)
        with self.assertRaises(cora.errors.WrongValue):
            T.center_by("mean")

    def test_compact(self):
        P = cora.sets.Polytope(
            np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 1.0]]),
            np.array([1.0, 4.0, 1.0, 0.0, 0.0, 5.0]),
        )
        self.assertEqual(P.compact().A.shape[0], 4)
        self.assertEqual(P.compact("aligned").A.shape[0], 5)
        self.assertEqual(P.compact("zeros").A.shape[0], 6)
        self.assertEqual(P.compact("A").A.shape[0], 4)
        # compact
        self.assertEqual(P.compact("AtoAe").A.shape[0], 6)
        self.assertEqual(square_vertices().compact("V").V.shape, (4, 2))
        self.assertEqual(P.compact("all", 1e-6).A.shape[0], 4)
        with self.assertRaises(cora.errors.WrongValue):
            P.compact("nope")
        with self.assertRaises(cora.errors.NotSupported):
            P.compact("V")

    def test_con_zonotope(self):
        T = triangle()
        for method in ("exact:supportFunc", "exact:vertices"):
            cz = T.con_zonotope(method)
            self.assertTrue(np.all(cz.contains(point(0.5, 0.5))))
            self.assertFalse(np.all(cz.contains(point(1.5, 1.5))))
        wide = cora.sets.Interval(np.array([-1.0, -1.0]), np.array([3.0, 3.0]))
        self.assertTrue(T.con_zonotope("exact:supportFunc", wide).contains(point(1.0, 0.5)))
        with self.assertRaises(cora.errors.WrongValue):
            T.con_zonotope("nope")
        with self.assertRaises(cora.errors.SpecialError):
            cora.sets.Polytope.inf(2).con_zonotope()

    def test_contains(self):
        # containment
        H, V = square_halfspaces(), square_vertices()
        for P in (H, V):
            self.assertTrue(np.all(P.contains(point(0.5, 0.5))))
            self.assertFalse(np.all(P.contains(point(1.5, 0.5))))
            self.assertIn(np.array([0.5, 0.5]), P)
        points = np.array([[0.5, 0.5], [2.0, 0.5]])
        self.assertFalse(np.all(H.contains(points)))
        # the methods, then intervals, zonotopes and polytopes as the argument
        for method in ("exact:venum", "exact:polymax", "approx"):
            self.assertTrue(np.all(H.contains(point(0.5, 0.5), method)))
        self.assertTrue(np.all(H.contains(cora.sets.Interval(np.array([0.2, 0.2]), np.array([0.8, 0.8])))))
        self.assertFalse(np.all(H.contains(cora.sets.Interval(np.array([0.5, 0.5]), np.array([1.5, 1.0])))))
        self.assertTrue(np.all(H.contains(cora.sets.Zonotope(np.array([0.5, 0.5]), 0.2 * EYE))))
        triangle = cora.sets.Polytope(np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8]]))
        self.assertTrue(np.all(H.contains(triangle)))
        self.assertTrue(np.all(H.contains(point(1.0 + 1e-6, 0.5), "exact", 1e-5)))
        with self.assertRaises(cora.errors.NoSpecificAlg):
            H.contains(point(0.5, 0.5), "nope")
        with self.assertRaises(cora.errors.DimensionMismatch):
            H.contains(point(0.5))

    def test_set_operations(self):
        H = square_halfspaces()
        # intersection
        Q = cora.sets.Polytope(np.vstack([-EYE, EYE]), np.array([-0.5, -0.5, 2.0, 2.0]))
        R = H.intersect(Q)
        self.assertTrue(np.all(R.contains(point(0.75, 0.75))))
        self.assertFalse(np.all(R.contains(point(0.25, 0.75))))
        clip = cora.sets.Interval(np.array([0.5, 0.5]), np.array([3.0, 3.0]))
        self.assertTrue(np.all(H.intersect(clip).contains(point(0.75, 0.75))))
        np.testing.assert_array_equal(H.intersect(point(0.5, 0.5)).V, [[0.5, 0.5]])
        self.assertEqual(H.intersect(point(3.0, 3.0)).V.shape, (0, 2))
        self.assertEqual(R.dim, (H & Q).dim)
        product = H.cart_prod(Q)
        self.assertEqual(product.dim, 4)
        self.assertTrue(np.all(product.contains(point(0.5, 0.5, 1.0, 1.0))))
        self.assertEqual(H.cart_prod(np.array([3.0])).dim, 3)
        self.assertEqual(H.cart_prod(cora.sets.Interval(np.array([0.0]), np.array([1.0]))).dim, 3)
        V1 = square_vertices()
        V2 = cora.sets.Polytope(SQUARE + np.array([2.0, 0.0]))
        hull = V1.convex_hull(V2)
        self.assertEqual(hull.V.shape, (4, 2))
        self.assertTrue(np.all(hull.contains(point(1.5, 0.5))))
        self.assertEqual(V1.enclose(V2).V.shape, (4, 2))
        # the second form: the hull of V1 and M V1 + V2
        H = V1.enclose(np.eye(2), V2)
        self.assertTrue(H.contains(V1))
        # convex hull
        self.assertEqual(V1.convex_hull(np.array([2.0, 0.5])).V.shape, (5, 2))
        self.assertEqual(V1.convex_hull(cora.sets.Polytope.empty(2)).V.shape, (4, 2))
        with self.assertRaises(cora.errors.DimensionMismatch):
            H.intersect(cora.sets.Polytope.inf(3))
        with self.assertRaises(cora.errors.DimensionMismatch):
            V1.convex_hull(point(1.0, 2.0, 3.0))

    def test_enclose_points_and_hausdorff(self):
        cloud = np.vstack([SQUARE, [[0.5, 0.5]]])
        P = cora.sets.Polytope.enclose_points(cloud)
        np.testing.assert_array_equal(P.V, SQUARE)
        self.assertEqual(cora.sets.Polytope.enclose_points(np.zeros((4, 3))).V.shape, (1, 3))
        shifted = cora.sets.Polytope(SQUARE + np.array([2.0, 0.0]))
        self.assertAlmostEqual(square_vertices().hausdorff_distance(shifted), 2.0, places=8)
        self.assertAlmostEqual(square_halfspaces().hausdorff_distance(square_vertices()), 0.0, places=8)
        big = cora.sets.Interval(np.array([0.0, 0.0]), np.array([2.0, 2.0]))
        self.assertAlmostEqual(square_vertices().hausdorff_distance(big), np.sqrt(2.0), places=8)
        self.assertAlmostEqual(square_vertices().hausdorff_distance(np.array([[3.0, 0.0]])), 2.0, places=8)
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.Polytope.enclose_points(np.zeros((2, 2, 3)))

    def test_the_generic_interface(self):
        # through the registry
        S = cora.sets.intersect(square_halfspaces(), square_halfspaces())
        self.assertIsInstance(S, cora.sets.Polytope)
        self.assertIsInstance(cora.sets.convex_hull(square_vertices(), square_vertices()), cora.sets.Polytope)
        product = cora.sets.cart_prod(square_halfspaces(), square_halfspaces())
        self.assertIsInstance(product, cora.sets.Polytope)
        self.assertTrue(np.all(cora.sets.contains(square_halfspaces(), square_vertices())))
        with cora.checks(False):
            self.assertEqual(square_vertices().interval().sup.shape, (2,))

    def test_batches(self):
        A = np.broadcast_to(np.vstack([EYE, -EYE]), (3, 4, 2)).copy()
        b = np.broadcast_to(np.array([1.0, 1.0, 0.0, 0.0]), (3, 4)).copy()
        P = cora.sets.Polytope(A, b)
        self.assertEqual(P.A.shape, (3, 4, 2))
        self.assertEqual(P.cart_prod(P).A.shape, (3, 8, 4))
        self.assertEqual(P.intersect(P).A.shape, (3, 8, 2))
        V = cora.sets.Polytope(np.broadcast_to(SQUARE, (3, 4, 2)).copy())
        self.assertEqual(V.interval().inf.shape, (3, 2))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

EYE = np.eye(2)

SQUARE_H = (np.vstack([EYE, -EYE]), np.array([1.0, 1.0, 0.0, 0.0]))


def square_vertices():
    return cora.sets.Polytope(SQUARE)


def square_halfspaces():
    return cora.sets.Polytope(*SQUARE_H)


def triangle():
    return cora.sets.Polytope(np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 1.0]]), np.array([0.0, 0.0, 2.0]))


def point(*x):
    return np.array(x, dtype=float)


# ===========================================  MAIN  =========================================== #


# run the tests
if __name__ == "__main__":
    unittest.main()

# ---------------------------------------  END OF CODE  ---------------------------------------- #

# ----------------------------------------  END OF CODE  ----------------------------------------- #
