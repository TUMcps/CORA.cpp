"""test_nonlinear_sys_poly_adaptive - NonlinearSys.reach with alg "polynomialization_adaptive"

The adaptive algorithm of [1] on polynomial zonotopes (the window of its first linear step, CORA's
linearSys initReach_adaptive, and the tuning of the steps) from Python: it tunes the step sizes
itself, so the times are positive, increasing and reach the horizon, the sets stay polynomial
zonotopes, and the sets hold simulated trajectories (seeded) of van der Pol from random points of
the start set, in the box of the set of the step each time lies in. A zonotope as the start set has
no such algorithm.

References:
   [1] L. Wetzlinger, M. Althoff, N. Kochdumper. "Adaptive parameter tuning for reachability
       analysis of nonlinear systems", NAHS 2022.
"""

# Authors:       Claude Sonnet 5.5
# Written:       16-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Mark Wetzlinger
# CORA: contDynamics/@linearSys/initReach_adaptive.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


def van_der_pol():
    return cora.dynamics.NonlinearSys(lambda x: [x[1], (1 - x[0] ** 2) * x[1] - x[0]], 2)


class PolynomializationAdaptive(unittest.TestCase):
    def setUp(self):
        self.X0 = cora.sets.Zonotope(np.array([1.4, 2.3]), 0.05 * np.eye(2))
        self.T = 0.3

    # the times the algorithm chose
    def test_the_adaptive_algorithm_chooses_the_steps(self):
        R = van_der_pol().reach(cora.sets.PolyZonotope(self.X0), alg="polynomialization_adaptive",
                                t_final=self.T)
        t = np.asarray(R.time)
        self.assertEqual(len(t), len(R.time_point))
        self.assertEqual(len(R.time_point), len(R.time_interval) + 1)
        self.assertEqual(t[0], 0.0)
        self.assertGreaterEqual(t[-1], self.T)
        self.assertTrue(np.all(np.diff(t) > 0))
        self.assertTrue(all(isinstance(Z, cora.sets.PolyZonotope) for Z in R.time_interval))

    # the sets hold simulated trajectories
    def test_the_sets_hold_the_trajectories(self):
        sys = van_der_pol()
        R = sys.reach(cora.sets.PolyZonotope(self.X0), alg="polynomialization_adaptive",
                      t_final=self.T)
        rng = np.random.default_rng(5)
        x0 = np.asarray(self.X0.center) + rng.uniform(-0.05, 0.05, (10, 2))
        h = 1e-3
        x = np.asarray(sys.simulate(x0, time_step=h, t_final=self.T).points())
        t = np.asarray(R.time)
        for s in range(x.shape[0]):
            k = min(int(np.searchsorted(t, s * h, side="left")) - 1, len(R.time_interval) - 1)
            box = R.time_interval[max(k, 0)].interval()
            self.assertTrue(np.all(np.asarray(box.inf) <= x[s] + 1e-9), s)
            self.assertTrue(np.all(x[s] <= np.asarray(box.sup) + 1e-9), s)

    # a zonotope is not a start set of this algorithm
    def test_a_zonotope_is_refused(self):
        with self.assertRaises(cora.errors.WrongValue):
            van_der_pol().reach(self.X0, alg="polynomialization_adaptive", t_final=self.T)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
