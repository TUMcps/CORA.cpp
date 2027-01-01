"""test_zonotope_more_operations - exact_plus, generator_length, is_bounded, is_full_dim, isequal,

is_intersecting, lift, norm, minnorm, intersect_strip, enclose_points, enclose_many and mink_diff
of Zonotope in Python, on numpy and Eigen alone.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
# Written:       03-November-2026
# Last update:   01-January-2027
# Reviewed:      ---

# CORA authors: Matthias Althoff, Mark Wetzlinger, Niklas Kochdumper, Adrian Kulmburg,
#               Tobias Ladner, Victor Gassmann
# CORA: contSet/@zonotope/exactPlus.m
# CORA: contSet/@zonotope/generatorLength.m
# CORA: contSet/@zonotope/isBounded.m
# CORA: contSet/@zonotope/isFullDim.m
# CORA: contSet/@zonotope/isequal.m
# CORA: contSet/@zonotope/isIntersecting_.m
# CORA: contSet/@zonotope/lift_.m
# CORA: contSet/@zonotope/norm_.m
# CORA: contSet/@zonotope/private/priv_norm_ub.m
# CORA: contSet/@zonotope/minnorm.m
# CORA: contSet/@zonotope/intersectStrip.m
# CORA: contSet/@zonotope/enclosePoints.m
# CORA: contSet/@zonotope/encloseMany.m
# CORA: contSet/@zonotope/minkDiff.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest
import warnings

import cora
import numpy as np


class ExactPlus(unittest.TestCase):
    def test_by_hand(self):
        Z = zonotope([0, 1], [[1, 0], [2, 1]])
        Z2 = zonotope([1, 1], [[1, 1]])
        S = Z.exact_plus(Z2)
        np.testing.assert_allclose(S.center, [1, 2])
        np.testing.assert_allclose(S.generators, [[2, 1], [2, 1]])
        np.testing.assert_allclose(Z.exact_plus(Z2, 0).generators, [[1, 0], [2, 1], [1, 1]])
        np.testing.assert_allclose(Z.exact_plus(Z2, k=5).generators, S.generators)

    def test_errors(self):
        Z = zonotope([0, 0], [[1, 0]])
        with self.assertRaises(cora.errors.DimensionMismatch):
            # exact sums with invalid arguments
            Z.exact_plus(zonotope([0], [[1]]))
        with self.assertRaises(cora.errors.WrongValue):
            Z.exact_plus(Z, -1)


class Measures(unittest.TestCase):
    def test_generator_length(self):
        rng = np.random.default_rng(4)
        Z = random_zonotope(rng, 4, 6)
        np.testing.assert_allclose(Z.generator_length(), np.linalg.norm(Z.generators, axis=1))
        self.assertEqual(Z.generator_length().shape, (6,))

    def test_is_bounded(self):
        self.assertTrue(random_zonotope(np.random.default_rng(1)).is_bounded())

    def test_is_full_dim(self):
        self.assertTrue(zonotope([0, 0], [[1, 0], [0, 1]]).is_full_dim())
        flat = zonotope([0, 0], [[1, 1], [2, 2]])
        self.assertFalse(flat.is_full_dim())
        thin = zonotope([0, 0], [[1, 0], [0, 1e-7]])
        self.assertFalse(thin.is_full_dim(tol=1e-6))  # CORA's tolerance
        self.assertTrue(thin.is_full_dim(tol=1e-8) and thin.is_full_dim())
        res, basis = flat.is_full_dim_subspace()
        self.assertFalse(res)
        np.testing.assert_allclose(np.abs(basis), np.sqrt(0.5) * np.ones((2, 1)))
        res, basis = thin.is_full_dim_subspace(1e-8)
        self.assertTrue(res)
        np.testing.assert_allclose(basis, np.eye(2))

    def test_the_rank_decides(self):
        rng = np.random.default_rng(6)
        for n, m in ((3, 2), (3, 3), (4, 7)):
            Z = random_zonotope(rng, n, m)
            self.assertEqual(Z.is_full_dim(), np.linalg.matrix_rank(Z.generators, tol=1e-6) == n)

    def test_errors(self):
        with self.assertRaises(cora.errors.WrongValue):
            zonotope([0], [[1]]).is_full_dim(tol=-1)

    def test_norm(self):
        Z = zonotope([1, -1], [[1, 0], [0, 2]])  # the interval [0, 2] x [-3, 1]
        self.assertAlmostEqual(Z.norm(), np.sqrt(13))
        self.assertEqual(Z.norm(1), 5)
        self.assertEqual(Z.norm(float("inf")), 3)
        # the exact norm: the largest norm of a vertex, here the corner (2, -3)
        self.assertAlmostEqual(float(Z.norm(2, "exact")), np.sqrt(13))
        self.assertAlmostEqual(float(Z.norm(2, "ub_convex")), np.sqrt(13), places=6)
        with self.assertRaises(cora.errors.WrongValue):
            Z.norm(3)

    def test_minnorm(self):
        value, x = zonotope([0, 0], [[1, 0], [0, 1]]).minnorm()
        self.assertAlmostEqual(value, 1)
        np.testing.assert_allclose(x, [0, -1], atol=1e-14)
        value, x = zonotope([3, 4], [[1, 1]]).minnorm()
        self.assertEqual(value, 0)
        # minnorm is the least facet distance
        np.testing.assert_allclose(x, [3, 4])

    def test_minnorm_batch_is_refused(self):
        Z = zonotope([0, 0], [[1, 0], [0, 1]])
        with self.assertRaises(cora.errors.NotSupported):
            cora.sets.Zonotope.stack([Z, Z]).minnorm()


class Equality(unittest.TestCase):
    def test_isequal(self):
        Z = zonotope([1, 2], [[1, 0], [0, 3]])
        # equality
        self.assertTrue(Z.isequal(Z))
        self.assertTrue(Z.isequal(zonotope([1, 2], [[0, -3], [-1, 0]])))
        self.assertFalse(Z.isequal(zonotope([1, 2.5], [[1, 0], [0, 3]])))
        self.assertTrue(zonotope([0], [[1], [1]]).isequal(zonotope([0], [[2]])))
        self.assertTrue(Z.isequal(zonotope([1 + 1e-9, 2], Z.generators), tol=1e-6))
        self.assertFalse(Z.isequal(zonotope([1 + 1e-9, 2], Z.generators)))
        self.assertFalse(Z.isequal(zonotope([1], [[1]])))

    def test_isequal_of_a_box_and_a_point(self):
        box = zonotope([1, 1.25], [[1, 0], [0, 0.25]])
        self.assertTrue(box.isequal(cora.sets.Interval(np.array([0, 1.0]), np.array([2, 1.5]))))
        self.assertFalse(box.isequal(cora.sets.Interval(np.array([0, 1.0]), np.array([2, 2.0]))))
        point = zonotope([1, 2], np.zeros((0, 2)))
        self.assertTrue(point.isequal(np.array([1.0, 2.0])))
        self.assertFalse(point.isequal(np.array([1.0, 2.5])))

    # errors
    def test_errors(self):
        Z = zonotope([0], [[1]])
        with self.assertRaises(cora.errors.WrongValue):
            Z.isequal(Z, tol=-1)
        with self.assertRaises(cora.errors.NotSupported):
            cora.sets.Zonotope.stack([Z, Z]).isequal(Z)


class Intersecting(unittest.TestCase):
    def test_by_hand(self):
        def square(x):
            return zonotope([x, 0], [[1, 0], [0, 1]])

        Z = square(0)
        self.assertTrue(np.all(Z.is_intersecting(square(1.5))))
        self.assertTrue(np.all(Z.is_intersecting(square(2))))
        self.assertFalse(np.all(Z.is_intersecting(square(3))))
        self.assertFalse(np.all(Z.is_intersecting(square(2 + 1e-6))))
        self.assertTrue(np.all(Z.is_intersecting(square(2 + 1e-6), tol=1e-5)))
        diamond = zonotope([0, 0], [[0.5, 0.5], [0.5, -0.5]])
        corner = cora.sets.Interval(np.array([0.6, 0.6]), np.array([1.0, 1.0]))
        self.assertFalse(np.all(diamond.is_intersecting(corner)))
        self.assertTrue(np.all(diamond.is_intersecting(corner, "approx")))
        # intersection with points and sets
        self.assertTrue(np.all(diamond.is_intersecting(np.array([0.5, 0.5]))))
        self.assertFalse(np.all(diamond.is_intersecting(np.array([[0.0, 0.0], [0.6, 0.6]]))))
        self.assertTrue(cora.sets.is_intersecting(Z, square(1.5)))

    def test_errors(self):
        Z = zonotope([0, 0], [[1, 0]])
        with self.assertRaises(cora.errors.DimensionMismatch):
            Z.is_intersecting(zonotope([0], [[1]]))
        with self.assertRaises(cora.errors.WrongValue):
            Z.is_intersecting(Z, "other")
        with self.assertRaises(cora.errors.NotSupported):
            cora.sets.Zonotope.stack([Z, Z]).is_intersecting(Z)


# lift by hand
class Lift(unittest.TestCase):
    def test_by_hand(self):
        Z = zonotope([1, 2, 3], [[1, 0, 0], [0, 2, 0]])
        L = Z.lift(3, [1, 2, 0])
        np.testing.assert_allclose(L.center, [3, 1, 2])
        np.testing.assert_allclose(L.generators, [[0, 1, 0], [0, 0, 2]])

    def test_errors(self):
        Z = zonotope([1, 2], [[1, 0]])
        with self.assertRaises(cora.errors.WrongValue):
            Z.lift(1, [0, 0])
        with self.assertRaises(cora.errors.WrongValue):
            Z.lift(3, [0, 3])
        with self.assertRaises(cora.errors.NotDefined):
            # lift with invalid dims
            Z.lift(3, [0, 2])


class IntersectStrip(unittest.TestCase):
    def setUp(self):
        self.Z = zonotope([0, 0], [[1, 0], [0, 1]])
        self.C, self.phi, self.y = np.array([[1.0, 0.0]]), np.array([0.5]), np.array([0.25])

    def test_gains_by_hand(self):
        Z, C, phi, y = self.Z, self.C, self.phi, self.y
        R = Z.intersect_strip(C, phi, y, np.array([[1.0], [0.0]]))
        np.testing.assert_allclose(R.center, [0.25, 0])
        np.testing.assert_allclose(R.generators, [[0, 0], [0, 1], [0.5, 0]])
        N = Z.intersect_strip(C, phi, y)
        np.testing.assert_allclose(N.center, [0.2, 0])
        np.testing.assert_allclose(N.generators, [[0.2, 0], [0, 1], [0.4, 0]])
        F = Z.intersect_strip(C, phi, y, "alamo-FRad")
        np.testing.assert_allclose(F.generators, N.generators)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            B = Z.intersect_strip(C, phi, y, "bravo")
        np.testing.assert_allclose(B.generators, [[0.5, 0], [0, 1]])
        observer = dict(E=np.zeros((2, 1)), F=np.array([[1.0]]), A=np.eye(2), C=C)
        # the strip intersection with an observer
        W = Z.intersect_strip(C, phi, y, observer)
        np.testing.assert_allclose(W.center, [0.125, 0])
        np.testing.assert_allclose(W.generators, [[0.5, 0], [0, 1], [0.25, 0]])

    # the gain of least volume bound is (1, 0) by hand: 4 |1 - l1| + 2 |l1| + 2 |l2|
    def test_alamo_volume_by_hand(self):
        Z, C, phi, y = self.Z, self.C, self.phi, self.y
        R = Z.intersect_strip(C, phi, y, "alamo-volume")
        np.testing.assert_allclose(R.center, [0.25, 0], atol=1e-12)
        np.testing.assert_allclose(R.generators, [[0, 0], [0, 1], [0.5, 0]], atol=1e-12)

    def test_gains_of_least_size(self):
        Z, C, phi, y = self.Z, self.C, self.phi, self.y

        def nuclear(R):
            return np.linalg.svd(R.generators, compute_uv=False).sum()

        R = Z.intersect_strip(C, phi, y, "svd")
        self.assertLessEqual(nuclear(R), nuclear(Z.intersect_strip(C, phi, y, "normGen")) + 1e-5)
        best = Z.intersect_strip(C, phi, y, "radius").ball_radius()
        self.assertLessEqual(best, Z.intersect_strip(C, phi, y).ball_radius() + 1e-5)

    def test_errors(self):
        Z, C, phi, y = self.Z, self.C, self.phi, self.y
        with self.assertRaises(cora.errors.WrongValue):
            Z.intersect_strip(C, phi, y, "other")
        # invalid shapes
        with self.assertRaises(cora.errors.DimensionMismatch):
            Z.intersect_strip(np.ones((1, 3)), phi, y)
        with self.assertRaises(cora.errors.WrongFieldValue):
            Z.intersect_strip(C, phi, y, dict(E=np.zeros((2, 1))))


class Enclosing(unittest.TestCase):
    def test_enclose_points_by_hand(self):
        points = np.array([[0.0, 0.0], [2.0, 2.0], [2.0, 0.0]])
        Z = cora.sets.Zonotope.enclose_points(points, np.eye(2))
        np.testing.assert_allclose(Z.center, [1, 1])
        np.testing.assert_allclose(Z.generators, np.eye(2))

    # invalid methods
    def test_enclose_points_errors(self):
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.Zonotope.enclose_points(np.zeros((3, 2)), "other")
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.Zonotope.enclose_points(np.zeros((0, 2)))

    def test_enclose_many(self):
        A, B = zonotope([0.5, 0.5], 0.5 * np.eye(2)), zonotope([2.5, 0.5], 0.5 * np.eye(2))
        E, inverse = cora.sets.Zonotope.enclose_many([A, B], np.array([1.0, 0.0]))
        np.testing.assert_allclose(E.center, [1.5, 0.5])
        np.testing.assert_allclose(E.generators, np.diag([1.5, 0.5]))
        np.testing.assert_allclose(inverse, np.eye(2))


# the Minkowski difference of squares, by hand


class MinkDiff(unittest.TestCase):
    def test_two_dimensions(self):
        def square(r, c=(0.0, 0.0)):
            return zonotope(c, r * np.eye(2))

        D = square(2, (1, 1)).mink_diff(square(1, (0, 0.5)))
        np.testing.assert_allclose(D.center, [1, 0.5])
        np.testing.assert_allclose(D.generators, np.eye(2))
        segment = zonotope([0, 0], [[0.5, 0.5]])
        for method in ("inner", "outer", "outer:coarse", "exact"):  # no "approx": not inner
            D = square(1).mink_diff(segment, method)
            np.testing.assert_allclose(D.generators, 0.5 * np.eye(2), atol=1e-9)
        np.testing.assert_allclose(square(1).mink_diff(np.array([0.25, 0.0])).center, [-0.25, 0])

    def test_three_dimensions(self):
        cube, small = zonotope(np.zeros(3), 2 * np.eye(3)), zonotope(np.zeros(3), 0.5 * np.eye(3))
        for method in ("inner", "outer", "outer:coarse", "exact"):  # no "approx": not inner
            np.testing.assert_allclose(cube.mink_diff(small, method).generators, 1.5 * np.eye(3), atol=1e-9)
        segment = zonotope(np.zeros(3), [[0.5, 0, 0]])
        np.testing.assert_allclose(cube.mink_diff(segment).generators, np.diag([1.5, 2, 2]), atol=1e-9)
        # a subtrahend that is flat
        with self.assertRaises(cora.errors.WrongValue):
            cube.mink_diff(segment, "exact")

    def test_a_box_warns_and_is_enclosed(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            box = cora.sets.Interval(np.array([-0.5, -0.5]), np.array([0.5, 0.5]))
            D = zonotope([0, 0], 2 * np.eye(2)).mink_diff(box)
        self.assertEqual(len(caught), 1)
        np.testing.assert_allclose(D.generators, 1.5 * np.eye(2), atol=1e-9)

    def test_further_methods_flat_and_other_classes(self):
        cube, small = zonotope(np.zeros(3), np.eye(3)), zonotope(np.zeros(3), 0.5 * np.eye(3))
        half = cube.mink_diff(small, "inner:RaghuramanKoeln").interval()
        np.testing.assert_allclose(half.sup, [0.5, 0.5, 0.5], atol=1e-9)
        box = cora.sets.Interval(np.array([1.0, 0, 0]), np.array([1.5, 0.5, 0.5]))
        D = cube.mink_diff(box, "outer:scaling")
        np.testing.assert_allclose(D.center, [-1.25, -0.25, -0.25])
        np.testing.assert_allclose(D.generators, 0.75 * np.eye(3))
        # a flat minuend: in its plane, translated by the subtrahend
        M = zonotope([1.0, 2, 7], [[2.0, 0, 2], [0, 2, 2]])
        S = zonotope([0.0, 0, 1], [[0.5, 0, 0.5], [0, 0.5, 0.5]])
        np.testing.assert_allclose(M.mink_diff(S, "exact").center, [1, 2, 6], atol=1e-9)
        P = cora.sets.Polytope(np.vstack([np.eye(2), -np.eye(2)]), 0.5 * np.ones(4))
        square = zonotope([0, 0], 2 * np.eye(2))
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            np.testing.assert_allclose(square.mink_diff(P).interval().sup, [1.5, 1.5], atol=1e-9)
            with self.assertRaises(cora.errors.NotSupported):
                square.mink_diff(P, "outer")

    def test_errors(self):
        cube, small = zonotope(np.zeros(3), np.eye(3)), zonotope(np.zeros(3), 0.5 * np.eye(3))
        with self.assertRaises(cora.errors.WrongValue):
            cube.mink_diff(zonotope(np.zeros(3), [[0.5, 0.5, 0]]), "outer:scaling")
        with self.assertRaises(cora.errors.WrongValue):
            cube.mink_diff(small, "other")
        with self.assertRaises(cora.errors.EmptySet):
            zonotope([0, 0], np.eye(2)).mink_diff(zonotope([0, 0], [[3, 0]]))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def zonotope(c, G):
    return cora.sets.Zonotope(np.array(c, dtype=float), np.array(G, dtype=float))


def random_zonotope(rng, n=3, m=4):
    return zonotope(10 * rng.standard_normal(n), rng.uniform(-1, 1, (m, n)))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
