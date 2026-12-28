"""test_spectra_shadow - spectrahedral shadows in Python

  HAND       a disk by its matrices and as an ellipsoid, its operations with other sets
             the programs: bounds, points, tests, polytopes, zonotopes, random points
  ERROR      matrices that are not symmetric, an unknown method or type
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Adrian Kulmburg
# CORA: contSet/@spectraShadow/spectraShadow.m
# CORA: contSet/@spectraShadow/Inf.m
# CORA: contSet/@spectraShadow/and_.m
# CORA: contSet/@spectraShadow/cartProd_.m
# CORA: contSet/@spectraShadow/convHull_.m
# CORA: contSet/@spectraShadow/copy.m
# CORA: contSet/@spectraShadow/display.m
# CORA: contSet/@spectraShadow/empty.m
# CORA: contSet/@spectraShadow/enclose.m
# CORA: contSet/@spectraShadow/generateESumRep.m
# CORA: contSet/@spectraShadow/getPrintSetInfo.m
# CORA: contSet/@spectraShadow/mtimes.m
# CORA: contSet/@spectraShadow/or.m
# CORA: contSet/@spectraShadow/plus.m
# CORA: contSet/@spectraShadow/project.m
# CORA: contSet/@capsule/spectraShadow.m
# CORA: contSet/@conZonotope/spectraShadow.m
# CORA: contSet/@ellipsoid/spectraShadow.m
# CORA: contSet/@interval/spectraShadow.m
# CORA: contSet/@polytope/spectraShadow.m
# CORA: contSet/@zonoBundle/spectraShadow.m
# CORA: contSet/@zonotope/spectraShadow.m
# CORA: contSet/@spectraShadow/dim.m
# CORA: contSet/@spectraShadow/center.m
# CORA: contSet/@spectraShadow/contains_.m
# CORA: contSet/@spectraShadow/interval.m
# CORA: contSet/@spectraShadow/isBounded.m
# CORA: contSet/@spectraShadow/isFullDim.m
# CORA: contSet/@spectraShadow/randPoint_.m
# CORA: contSet/@spectraShadow/representsa_.m
# CORA: contSet/@spectraShadow/supportFunc_.m
# CORA: contSet/@spectraShadow/zonotope.m
# CORA: contSet/@spectraShadow/polytope.m
# CORA: contSet/@spectraShadow/plot.m
# CORA: contSet/@spectraShadow/conZonotope.m
# CORA: contSet/@spectraShadow/conPolyZono.m
# CORA: contSet/@spectraShadow/polyZonotope.m
# CORA: contSet/@spectraShadow/zonoBundle.m
# CORA: contSet/@spectraShadow/generateRandom.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class SpectraShadow(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_the_matrices(self):
        disk = cora.sets.SpectraShadow(DISK)
        self.assertEqual((disk.dim, disk.num_generators), (2, 2))
        self.assertTrue(holds(disk, [0.6, 0.8]))
        self.assertFalse(holds(disk, [0.7, 0.8]))
        moved = cora.sets.SpectraShadow(DISK, np.array([1.0]), np.array([[2.0], [0.0]]))
        np.testing.assert_allclose(moved.c, [1.0])
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            cora.sets.SpectraShadow(np.array([[[1.0, 2.0], [0.0, 1.0]]]))

    def test_the_operations(self):
        # the disk and the box as an intersection, a sum, a product, a hull and an image
        E = cora.sets.SpectraShadow(cora.sets.Ellipsoid(np.zeros(2), np.eye(2)))
        box = cora.sets.SpectraShadow(cora.sets.Interval(np.zeros(2), np.ones(2)))
        # the variables of both sets, then the common point
        self.assertTrue(holds(E.intersect(box), [0.6, 0.8, 0.2, 0.6, 0.6, 0.8]))
        self.assertFalse(holds(E.intersect(box), [-0.6, 0.8, -1, 0.6, -0.6, 0.8]))
        self.assertEqual(E.plus(box).num_generators, 4)
        self.assertEqual(E.cart_prod(box).dim, 4)
        self.assertEqual(E.convex_hull(box).dim, 2)
        np.testing.assert_allclose(E.linear_map(np.array([[2.0, 0.0]])).G, [[0.0], [0.0], [2.0], [0.0]])
        # the inequality on the points
        B, C = box.existential()
        self.assertEqual((B.shape[0], C.shape[0]), (3, 2))
        self.assertEqual(cora.sets.SpectraShadow.inf(3).dim, 3)

    def test_the_other_sets(self):
        Z = cora.sets.Zonotope(np.array([1.0]), np.array([[2.0]]))
        sets = [cora.sets.Interval(np.array([-1.0]), np.array([3.0])), Z,
                cora.sets.ConZonotope(Z), cora.sets.ZonoBundle([Z])]
        for S in sets:
            self.assertTrue(holds(S.spectra_shadow(), [1.0]), type(S))
            self.assertFalse(holds(S.spectra_shadow(), [1.1]), type(S))
        # a ray, and the variables of the ball and of the segment
        P = cora.sets.Polytope(np.array([[1.0]]), np.array([3.0]))
        self.assertTrue(holds(P.spectra_shadow(), [3.0]))
        self.assertFalse(holds(P.spectra_shadow(), [3.1]))
        C = cora.sets.Capsule(np.array([1.0]), np.array([1.0]), 1.0)
        self.assertEqual(C.spectra_shadow().num_generators, 2)

    def test_the_operations_that_give_new_sets(self):
        box = cora.sets.SpectraShadow(cora.sets.Interval(np.zeros(2), np.ones(2)))
        np.testing.assert_allclose(box.project([1]).c, [0.5])
        np.testing.assert_allclose(box.plus(np.array([1.0, 2.0])).c, [1.5, 2.5])
        self.assertEqual(box.unite(box).dim, 2)
        self.assertEqual(box.enclose(np.eye(2), box).dim, 2)
        # the sets made by name
        self.assertEqual(cora.sets.SpectraShadow.empty(2).dim, 2)
        self.assertEqual(cora.sets.SpectraShadow.generate_random(cora.Rng(1), 3).dim, 3)
        self.assertIn("dimension 2", str(box))

    def test_the_bounds(self):
        disk = cora.sets.SpectraShadow(cora.sets.Ellipsoid(np.array([1.0, 2.0]), np.eye(2)))
        d = np.array([3.0, 4.0])
        self.assertAlmostEqual(float(disk.support_function(d)), 16.0, places=5)
        self.assertAlmostEqual(float(disk.support_function(d, "lower")), 6.0, places=5)
        np.testing.assert_allclose(disk.support_vector(np.array([0.0, 2.0])).x, [1.0, 3.0], atol=1e-4)
        np.testing.assert_allclose(disk.interval().sup, [2.0, 3.0], atol=1e-5)
        # boundedness
        self.assertTrue(disk.is_bounded())
        self.assertFalse(cora.sets.SpectraShadow.inf(2).is_bounded())

    # the tests of a disk
    def test_the_tests(self):
        # points, sets and kinds
        disk = cora.sets.SpectraShadow(cora.sets.Ellipsoid(np.array([1.0, 2.0]), np.eye(2)))
        self.assertTrue(disk.contains(disk.center))
        self.assertFalse(disk.contains(np.array([2.1, 2.0])))
        small = cora.sets.Zonotope(np.array([1.0, 2.0]), 0.5 * np.eye(2))
        self.assertTrue(disk.contains(small))
        self.assertTrue(disk.contains(small, "approx"))
        self.assertTrue(cora.sets.SpectraShadow.empty(2).representsa("emptySet"))
        self.assertFalse(disk.representsa("point"))
        self.assertTrue(disk.is_full_dim())
        full, X = disk.linear_map(np.array([[1.0, 0.0], [1.0, 0.0]])).is_full_dim_subspace()
        self.assertFalse(full)
        self.assertEqual(X.shape, (2, 1))
        with self.assertRaises(cora.errors.NotSupported):
            disk.contains(small, "sampling")

    def test_the_sets_around(self):
        disk = cora.sets.SpectraShadow(cora.sets.Ellipsoid(np.array([1.0, 2.0]), np.eye(2)))
        d = np.array([1.0, 1.0])
        edge = 3.0 + np.sqrt(2.0)
        self.assertLess(float(disk.polytope().support_function(d)), edge + 1e-6)
        self.assertGreaterEqual(float(disk.polytope("outer").support_function(d)), edge - 1e-9)
        # every class that starts from the zonotope
        for S in [disk.zonotope(), cora.sets.ConZonotope(disk), cora.sets.PolyZonotope(disk),
                  cora.sets.ConPolyZono(disk), disk.zono_bundle(), cora.sets.Zonotope(disk)]:
            np.testing.assert_allclose(S.interval().sup, [2.0, 3.0], atol=1e-4)
        self.assertEqual(disk.vertices().shape[1], 2)
        cora.plotting.plot(disk)

    def test_the_random_points(self):
        box = cora.sets.SpectraShadow(cora.sets.Interval(np.zeros(2), np.ones(2)))
        for kind in ["standard", "extreme", "uniform:ballWalk", "uniform:billiardWalk"]:
            p = box.rand_point(4, kind)
            self.assertEqual(p.shape, (4, 2))
            self.assertTrue(box.contains(p, tol=1e-6).all(), kind)
        S = cora.sets.SpectraShadow.generate_random(cora.Rng(2), 2, is_bounded=False,
                                                    is_degenerate=True)
        self.assertFalse(S.is_bounded())
        self.assertFalse(S.is_full_dim())


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


DISK = np.array([np.eye(2), [[1.0, 0.0], [0.0, -1.0]], [[0.0, 1.0], [1.0, 0.0]]])


def holds(S, beta):
    """Whether the variables solve the matrix inequality of the set."""
    M = S.A[0] + np.tensordot(beta, S.A[1:], axes=1)
    return bool(np.linalg.eigvalsh(M).min() >= -1e-9)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
