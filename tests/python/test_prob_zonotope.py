"""test_prob_zonotope - the ProbZonotope class in Python: construction, conversions, maps, densities
"""

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
# CORA: contSet/@probZonotope/probZonotope.m
# CORA: contSet/@probZonotope/center.m
# CORA: contSet/@probZonotope/dim.m
# CORA: contSet/@probZonotope/mean.m
# CORA: contSet/@probZonotope/sigma.m
# CORA: contSet/@probZonotope/generators.m
# CORA: contSet/@probZonotope/zonotope.m
# CORA: contSet/@probZonotope/interval.m
# CORA: contSet/@probZonotope/sup.m
# CORA: contSet/@probZonotope/max.m
# CORA: contSet/@probZonotope/plus.m
# CORA: contSet/@probZonotope/mtimes.m
# CORA: contSet/@probZonotope/abs.m
# CORA: contSet/@probZonotope/project.m
# CORA: contSet/@probZonotope/reduce.m
# CORA: contSet/@probZonotope/polytope.m
# CORA: contSet/@probZonotope/vertices_.m
# CORA: contSet/@probZonotope/randPoint_.m
# CORA: contSet/@probZonotope/representsa_.m
# CORA: contSet/@probZonotope/enclose.m
# CORA: contSet/@probZonotope/enclosingProbability.m
# CORA: contSet/@probZonotope/pyramid.m
# CORA: contSet/@probZonotope/generateRandom.m
# CORA: contSet/@probZonotope/display.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.sets import Polytope, ProbZonotope, Zonotope


class ProbZonotopeTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        # CORA's example: the means Z1 = [10 1 -2; 0 1 1], the generators G = [0.6 1.2; 0.6 -1.2]
        self.Z = Zonotope(np.array([10.0, 0.0]), np.array([[1.0, 0.0], [-2.0, 1.0]]))
        self.P = ProbZonotope(self.Z, np.array([[0.6, 0.6], [1.2, -1.2]]))

    def test_construction_and_accessors(self):
        # the covariance is G G' of the generators as columns
        np.testing.assert_allclose(self.P.sigma, [[1.8, -1.08], [-1.08, 1.8]], atol=1e-14)
        np.testing.assert_array_equal(self.P.center, [10, 0])
        self.assertEqual(self.P.dim, 2)
        self.assertEqual(self.P.gamma, 2.0)
        self.assertEqual(self.P.mean.nr_generators, 2)
        # from the covariance; the generators are a square root of it
        Q = ProbZonotope.from_covariance(self.Z, self.P.sigma, gamma=3.0)
        self.assertEqual(Q.gamma, 3.0)
        G = self.P.generators
        np.testing.assert_allclose(G.T @ G, self.P.sigma, atol=1e-12)
        # generators of another dimension, an indefinite covariance
        with self.assertRaises(cora.errors.DimensionMismatch):
            ProbZonotope(self.Z, np.array([[1.0, 2.0, 3.0]]))
        with self.assertRaises(cora.errors.WrongValue):
            ProbZonotope.from_covariance(self.Z, np.array([[1.0, 2.0], [2.0, 1.0]]))

    def test_conversions(self):
        # the box of the confidence set at gamma = 2: 10 +- 6.6 and 0 +- 4.6
        I = self.P.interval()
        np.testing.assert_allclose(I.inf, [3.4, -4.6], atol=1e-12)
        np.testing.assert_allclose(I.sup, [16.6, 4.6], atol=1e-12)
        self.assertAlmostEqual(self.P.sup_norm(), 16.6)
        # the confidence set, the polytope and the vertices of the means
        self.assertEqual(self.P.zonotope(1.0).nr_generators, 4)
        self.assertAlmostEqual(self.P.polytope().volume(), 4.0)
        self.assertEqual(self.P.vertices().shape, (4, 2))
        with self.assertRaises(cora.errors.WrongValue):
            self.P.interval(-1.0)

    def test_densities(self):
        # the peak 1 / (2 pi sqrt(det Sigma)), and on the 2-sigma bound
        peak = 1 / (2 * np.pi * 1.44)
        self.assertAlmostEqual(self.P.max_density(0.0), peak)
        self.assertAlmostEqual(self.P.max_density(2.0), peak * np.exp(-2))
        # the grid of the enclosing density reaches the peak inside the means
        X, Y, F = self.P.enclosing_probability(2.0, [0, 1])
        self.assertEqual(X.shape, (20, 20))
        self.assertEqual(Y.shape, (20, 20))
        self.assertAlmostEqual(F.max(), peak)
        Q = Polytope(self.P.zonotope(4.0))
        self.assertGreater(self.P.pyramid([3.0, 2.0, 1.0], Q), 0.0)
        with self.assertRaises(cora.errors.WrongValue):
            self.P.enclosing_probability(2.0, [0])

    def test_sums_and_maps(self):
        # sums: the covariances add, a zonotope or a point moves the means
        np.testing.assert_allclose((self.P + self.P).sigma, 2 * self.P.sigma)
        np.testing.assert_array_equal((self.P + self.Z).center, [20, 0])
        np.testing.assert_array_equal((self.Z + self.P).center, [20, 0])
        np.testing.assert_array_equal((self.P + np.array([1.0, 2.0])).center, [11, 2])
        np.testing.assert_array_equal(self.P.plus(np.array([1.0, 2.0])).center, [11, 2])
        # maps: a number scales the covariance by its square, a matrix M by M Sigma M'
        np.testing.assert_allclose((2 * self.P).sigma, 4 * self.P.sigma)
        np.testing.assert_allclose((self.P * 2).sigma, 4 * self.P.sigma)
        L = np.array([[1.0, 1.0]]) @ self.P
        np.testing.assert_allclose(L.sigma, [[1.44]], atol=1e-14)
        np.testing.assert_allclose(self.P.linear_map(np.eye(2)).sigma, self.P.sigma)
        with self.assertRaises(cora.errors.DimensionMismatch):
            self.P.plus(np.array([1.0, 2.0, 3.0]))

    def test_operations(self):
        # abs, project, reduce and representsa
        np.testing.assert_array_equal(self.P.abs().sigma, self.P.sigma)
        np.testing.assert_allclose(self.P.project([1]).sigma, [[1.8]])
        self.assertLessEqual(self.P.reduce(1).mean.nr_generators, 2)
        self.assertTrue(self.P.representsa("probZonotope"))
        self.assertFalse(self.P.representsa("emptySet"))
        # enclose: stable dynamics map the covariance, unstable ones keep it
        A = np.array([[-1.0, 0.0], [0.0, -2.0]])
        E = np.diag(np.exp([-1.0, -2.0]))
        np.testing.assert_allclose(self.P.enclose(A).sigma, E @ self.P.sigma @ E, atol=1e-12)
        np.testing.assert_array_equal(self.P.enclose(-A, np.zeros(2)).sigma, self.P.sigma)
        # random points and random probabilistic zonotopes
        rng = cora.Rng(5)
        self.assertEqual(self.P.rand_point(7, rng=rng).shape, (7, 2))
        R = ProbZonotope.generate_random(cora.Rng(1), dimension=3, nr_generators=2)
        self.assertEqual(R.dim, 3)
        self.assertEqual(R.mean.nr_generators, 0)

    def test_display(self):
        # the block, the JSON and the code
        self.assertTrue(str(self.P).startswith("ProbZonotope (dimension 2, 2 generators)"))
        self.assertIn('"type":"ProbZonotope"', self.P.to_json())
        self.assertTrue(self.P.print_code().startswith("ProbZonotope.from_covariance("))


# ===========================================  MAIN  =========================================== #


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
