"""test_nonlinear_sys_verify - NonlinearSys.verify of an STL formula in Python.
"""

# Authors:       Claude Opus 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# PROPERTY: contDynamics/@contDynamics/verify.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


sp = cora.specification


class Verify(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_verdicts(self):
        # a damped pendulum from a small box: the angle stays below 1, not below 0.3
        sys = cora.dynamics.NonlinearSys(lambda x: [x[1], -cora.tensor.sin(x[0]) - 0.5 * x[1]], 2)
        X0 = cora.sets.Zonotope([0.5, 0.0], [[0.02, 0.0], [0.0, 0.02]])
        x = sp.StlExpr.variables("x", 2)
        below = (x[0] < 1.0).globally(sp.StlInterval(0, 1))
        small = (x[0] < 0.3).globally(sp.StlInterval(0, 1))
        self.assertTrue(sys.verify(X0, below, t_final=1.0, time_step=0.05))
        self.assertFalse(sys.verify(X0, small, t_final=1.0, time_step=0.05))
        self.assertTrue(sys.verify(X0, below, t_final=1.0, time_step=0.05, method="signals"))
        # runs from the initial set satisfy the formula that holds
        runs = sys.simulate_random(X0, alg="standard", time_step=0.05, num_samples=20, t_final=1.0,
                                   rng=cora.Rng(4))
        self.assertTrue(all(np.asarray(runs.points_at(k))[:, 0].max() < 1.0 for k in range(runs.num_steps)))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
