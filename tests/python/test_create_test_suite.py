"""test_create_test_suite - random test suites of discrete-time systems in Python.
"""

# Authors:       Claude Opus 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# PROPERTY: contDynamics/@contDynamics/createTestSuite.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


def system():
    return cora.dynamics.LinearSysDT([[0.9, 0.1], [-0.1, 0.9]], 0.1, B=[[0.0], [0.1]], c=[0.01, 0.0],
                                     C=[[1.0, 0.0]], D=[[0.2]], k=[0.5])


R0 = cora.sets.Zonotope([0.0, 0.0], [[0.05, 0.0], [0.0, 0.05]])
U = cora.sets.Zonotope([0.0], [[0.2]])


class CreateTestSuite(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_own_suite_conforms(self):
        # a suite drawn from the true sets conforms to them, by both checks
        suite = cora.dynamics.create_test_suite(system(), R0, 8, 4, 5, input_set=U, p_extr=0.5,
                                                rng=cora.Rng(3))
        self.assertEqual(np.asarray(suite.y).shape, (4, 5, 8, 1))
        for alg in ("dyn", "brute_force"):
            self.assertTrue(system().isconform(suite, R0, input_set=U, tol=1e-9, alg=alg).conform)
        half = cora.sets.Zonotope([0.0], [[0.1]])
        self.assertFalse(system().isconform(suite, R0, input_set=half, tol=1e-9).conform)

    def test_the_curves_and_the_seed(self):
        # pinned parameters: a window of 5 steps from step 3, clamped to [-1, 1]
        p = [-1.0, 1.0, 0.5, 0.5, 0.8, 2.0]
        box = cora.sets.Interval(p, p)
        for curve in ("rand", "randn", "bezier", "sigmoid", "sin_wave"):
            suite = cora.dynamics.create_test_suite(system(), R0, 10, 1, 1, input_set=U,
                                                    input_curve=[curve], curve_set=box,
                                                    rng=cora.Rng(4))
            u = np.asarray(suite.u)[0, :, 0]
            self.assertTrue(np.all(u[[0, 1, 7, 8, 9]] == 0) and np.all(np.abs(u) <= 1), curve)
        a = cora.dynamics.create_test_suite(system(), R0, 6, 2, 2, input_set=U, rng=cora.Rng(5))
        b = cora.dynamics.create_test_suite(system(), R0, 6, 2, 2, input_set=U, rng=cora.Rng(5))
        np.testing.assert_array_equal(np.asarray(a.y), np.asarray(b.y))

    def test_refusals(self):
        with self.assertRaises(cora.errors.CORAError):
            cora.dynamics.create_test_suite(system(), R0, 5, 1, 1, input_curve=["square"])
        with self.assertRaises(cora.errors.CORAError):
            cora.dynamics.create_test_suite(system(), R0, 5, 1, 1, p_extr=2.0)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
