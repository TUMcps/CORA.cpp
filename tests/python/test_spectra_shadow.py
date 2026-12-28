"""test_spectra_shadow - spectrahedral shadows in Python

  HAND       a disk by its matrices and as an ellipsoid, its operations with other sets
  ERROR      matrices that are not symmetric, and every operation that needs a semidefinite program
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
        self.assertEqual(cora.sets.SpectraShadow.empty(2).dim, 2)
        self.assertEqual(cora.sets.SpectraShadow.generate_random(cora.Rng(1), 3).dim, 3)
        self.assertIn("dimension 2", str(box))

    def test_no_semidefinite_solver(self):
        S = cora.sets.SpectraShadow(DISK)
        for refused in (S.interval, lambda: S.center, S.zonotope, S.polytope, S.is_bounded):
            with self.assertRaises(cora.errors.NotSupported):
                refused()


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


DISK = np.array([np.eye(2), [[1.0, 0.0], [0.0, -1.0]], [[0.0, 1.0], [1.0, 0.0]]])


def holds(S, beta):
    """Whether the variables solve the matrix inequality of the set."""
    M = S.A[0] + np.tensordot(beta, S.A[1:], axes=1)
    return bool(np.linalg.eigvalsh(M).min() >= -1e-9)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
