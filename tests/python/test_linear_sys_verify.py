"""test_linear_sys_verify - the verify API in Python: keywords, the algorithm names, VerifyResult

and Falsification (the algorithms themselves are tested in C++).
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       02-November-2026
# Last update:   22-December-2026
# Reviewed:      ---

# CORA authors: Tobias Ladner
# CORA: contDynamics/@linearSys/verify.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Verify(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.sys = cora.dynamics.LinearSys(np.array([[-1.0]]), np.array([[1.0]]))
        self.problem = dict(initial_set=cora.sets.Zonotope(np.array([1.0]), np.array([[0.1]])),
                            input_set=cora.sets.Zonotope(np.array([0.0]), np.array([[0.1]])), t_final=1.0)
        # the safe set x <= 5
        self.specs = [
            cora.specification.Specification.safe_set(cora.sets.Polytope(np.array([[1.0]]), np.array([5.0])))
        ]

    def test_an_unknown_algorithm_is_refused_with_the_known_names(self):
        with self.assertRaisesRegex(ValueError, "reach_avoid_zonotope"):
            self.sys.verify(**self.problem, specs=self.specs, alg="reach_avoid_unknown")

    def test_an_unknown_keyword_is_refused_with_the_closest_name(self):
        with self.assertRaisesRegex(cora.errors.RedundantNameValuePair, "t_final"):
            self.sys.verify(**self.problem, specs=self.specs, t_finl=2.0)

    def test_verify_gives_a_result(self):
        for alg in ("reach_avoid_support_function", "reach_avoid_zonotope"):
            res = self.sys.verify(**self.problem, specs=self.specs, alg=alg)
            self.assertIsInstance(res, cora.dynamics.VerifyResult)
            self.assertIsInstance(res.verified, bool)
            self.assertTrue(
                res.falsification is None or isinstance(res.falsification, cora.dynamics.Falsification)
            )

    def test_every_algorithm_gives_the_initial_state_as_a_vector(self):
        # x <= 0.5 is violated at the start by every initial state in [0.9, 1.1]
        specs = [
            cora.specification.Specification.safe_set(cora.sets.Polytope(np.array([[1.0]]), np.array([0.5])))
        ]
        for alg in ("reach_avoid_support_function", "reach_avoid_zonotope"):
            res = self.sys.verify(**self.problem, specs=specs, alg=alg)
            self.assertIsNotNone(res.falsification, alg)
            self.assertEqual(np.shape(res.falsification.x0), (1,), alg)

    def test_a_missing_specification_list_is_described(self):
        # verify needs the specifications
        with self.assertRaisesRegex(ValueError, "specs"):
            self.sys.verify(**self.problem)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
