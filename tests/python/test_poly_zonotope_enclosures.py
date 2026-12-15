"""test_poly_zonotope_enclosures - PolyZonotope enclosures, splits, handles and Taylor models in Python.
"""

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Victor Gassmann
# CORA: contSet/@polyZonotope/split.m
# CORA: contSet/@polyZonotope/polytope.m
# CORA: contSet/@polyZonotope/ellipsoid.m
# CORA: contSet/@polyZonotope/containsPointSet.m
# CORA: contSet/@polyZonotope/approxVolumeRatio.m
# CORA: contSet/@polyZonotope/generateRandom.m
# CORA: contSet/@polyZonotope/conPolyZono.m
# CORA: contSet/@polyZonotope/taylm.m
# CORA: contSet/@polyZonotope/fhandle.m
# CORA: contSet/@polyZonotope/jacobianHandle.m
# CORA: contSet/@polyZonotope/hessianHandle.m
# CORA: contSet/@polyZonotope/addedTermsHessian.m
# CORA: contSet/@taylm/polyZonotope.m
# CORA: contSet/@taylm/conPolyZono.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Enclosures(unittest.TestCase):
    # polytope, ellipsoid and split contain the points of the set
    def test_enclosures(self):
        P = known()
        x = points(P)
        self.assertTrue(P.polytope().contains(x, "exact", 1e-8).all())
        D = np.array([[1.0, 0.0], [1.0, 1.0]])
        self.assertTrue(P.polytope(D).contains(x, "exact", 1e-8).all())
        self.assertTrue(P.ellipsoid("interval").contains(x, "exact", 1e-8).all())
        self.assertTrue(cora.sets.Polytope(P).contains(x, "exact", 1e-8).all())
        P1, P2 = P.split(0)
        in1 = np.asarray(P1.zonotope().contains(x, "exact", 1e-8))
        in2 = np.asarray(P2.zonotope().contains(x, "exact", 1e-8))
        inside = np.logical_or(in1, in2)
        self.assertTrue(np.all(inside))
        self.assertEqual(len(P.split()), 2)

    # contains_point_set, approx_volume_ratio and generate_random
    def test_queries(self):
        P = known()
        self.assertTrue(P.contains_point_set(points(P)))
        self.assertFalse(P.contains_point_set(np.array([[100.0, 100.0]])))
        self.assertGreater(P.approx_volume_ratio(), 0.0)
        self.assertGreaterEqual(P.approx_volume_ratio("pca"), 0.0)
        R = cora.sets.PolyZonotope.generate_random(cora.Rng(3), 3, None, 5, 2, 1)
        self.assertEqual(R.dim, 3)
        self.assertEqual(len(R.id), 2)
        with self.assertRaises(cora.errors.WrongValue):
            P.approx_volume_ratio("x")


class Handles(unittest.TestCase):
    # the polynomial and its derivatives as expressions
    def test_handles(self):
        P = known()
        f = P.fhandle()
        self.assertAlmostEqual(f[0].eval([0.5, -1.0]), 2.25)
        J = P.jacobian_handle()
        self.assertAlmostEqual(J[0][0].eval([0.5, -1.0]), 4.0)
        self.assertTrue(J[0][1].is_zero())
        H = P.project([0]).hessian_handle()
        self.assertAlmostEqual(H[0][0].eval([0.5, -1.0]), 6.0)
        A = P.added_terms_hessian()
        self.assertAlmostEqual(A[0][1].eval([0.5, -1.0, 1.0, 2.0]), 4.0)


class Conversions(unittest.TestCase):
    # the constrained set and the Taylor models
    def test_conversions(self):
        P = known()
        C = P.con_poly_zono()
        self.assertEqual(C.A.shape[0], 0)
        T = cora.sets.Taylm.from_poly_zonotope(P)
        self.assertEqual(len(T), 2)
        self.assertEqual(T[0].num_vars, 3)
        R = cora.sets.Taylm.poly_zonotope(T)
        np.testing.assert_allclose(R.c, P.c)
        self.assertTrue(cora.sets.PolyZonotope(T).isequal(R))
        self.assertEqual(cora.sets.Taylm.con_poly_zono(T).dim, 2)
        self.assertEqual(cora.sets.ConPolyZono(T).dim, 2)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def known():
    """f0 = 1 + a + 3 a^2 + 0.5 b1, f1 = 2 a b + a^2 on the factors a (id 1) and b (id 2)."""
    return cora.sets.PolyZonotope(
        np.array([1.0, 0.0]),
        np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 1.0]]),
        np.array([[0.5, 0.0]]),
        np.array([[1, 1, 2], [0, 1, 0]]),
        [1, 2],
    )


def points(P, N=30):
    """N random points of P, one per row."""
    return np.asarray(P.rand_point(N, "standard", cora.Rng(5)))


# ===========================================  MAIN  =========================================== #


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------  END OF CODE  ----------------------------------------- #
