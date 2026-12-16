"""test_lin_error_bound - the error bookkeeping of the adaptive algorithm, through verify in Python

verify's zonotope algorithm tunes its step sizes by LinErrorBound (C++ only, compared with
CORALean in test_lean_linear_sys_error_bookkeeping.cpp): with an input set, so that the share of
the reduction error is taken, a safe set far away is verified and one the start leaves is not.
"""

# Authors:       Claude Opus 5.5
# Written:       16-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp: coracpp/global/lin_error_bound

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class LinErrorBound(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.sys = cora.dynamics.LinearSys(np.array([[-1.0, 2.0], [-2.0, -1.0]]), np.array([[1.0], [0.5]]))
        self.problem = dict(
            initial_set=cora.sets.Zonotope(np.array([1.0, 0.0]), 0.05 * np.eye(2)),
            input_set=cora.sets.Zonotope(np.array([0.0]), np.array([[0.1]])),
            t_final=2.0,
        )

    def test_a_safe_set_far_away_is_verified(self):
        # x_1 <= 5 holds with a wide margin
        spec = cora.specification.Specification.safe_set(
            cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([5.0]))
        )
        res = self.sys.verify(**self.problem, specs=[spec], alg="reach_avoid_zonotope")
        self.assertTrue(res.verified)

    def test_a_safe_set_the_start_leaves_is_not_verified(self):
        # x_1 <= 0.5 fails at the start
        spec = cora.specification.Specification.safe_set(
            cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([0.5]))
        )
        res = self.sys.verify(**self.problem, specs=[spec], alg="reach_avoid_zonotope")
        self.assertFalse(res.verified)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
