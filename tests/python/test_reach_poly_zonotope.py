"""test_reach_poly_zonotope - reach from a polynomial zonotope in Python, as in C++.

LinearSys, LinearSysDT and NonlinearSysDT take a PolyZonotope as the initial set: the class is
looked at once, the results are ReachSetPolyZonotope with PolyZonotope sets, the problem class
ReachProblemPolyZonotope runs the same, and the messages that refuse a set or an algorithm name
the lacking operation as the C++ calls do.
"""

# Authors:       Claude Opus 5.5
# Written:       14-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: CORA's reach calls the methods of whatever set class it gets

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import (
    LinearSys,
    LinearSysDT,
    NonlinearSysDT,
    ReachProblemPolyZonotope,
    ReachSetPolyZonotope,
)
from cora.errors import NotSupported
from cora.sets import Ellipsoid, Interval, PolyZonotope, Zonotope


# a box around (1, 0.5) as a polynomial zonotope
def aux_start():
    return PolyZonotope(Zonotope(np.array([1.0, 0.5]), 0.05 * np.eye(2)))


# the sets keep the class of the initial set
class ReachPolyZonotope(unittest.TestCase):
    # every test runs on the Eigen backend
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.lin = LinearSys(np.array([[-1.0, -4.0], [4.0, -1.0]]), np.array([[1.0], [0.5]]))

    def test_linear_sys_keeps_the_class(self):
        # standard and wrapping_free, by keywords and by the problem class
        U = Zonotope(np.array([0.1]), np.array([[0.2]]))
        for alg in ["standard", "wrapping_free"]:
            R = self.lin.reach(
                initial_set=aux_start(), input_set=U, t_final=0.2, alg=alg, time_step=0.05
            )
            self.assertIsInstance(R, ReachSetPolyZonotope)
            self.assertIsInstance(R.time_point[-1], PolyZonotope)
            self.assertIsInstance(R.time_interval[-1], PolyZonotope)
        problem = ReachProblemPolyZonotope(initial_set=aux_start(), t_final=0.2)
        P = self.lin.reach(problem, "standard", time_step=0.05)
        K = self.lin.reach(initial_set=aux_start(), t_final=0.2, time_step=0.05)
        np.testing.assert_array_equal(P.time_point[-1].center, K.time_point[-1].center)

    def test_linear_sys_dt_matches_the_zonotope_run(self):
        # unreduced, the boxes of the polynomial run are those of the zonotope run
        sys = LinearSysDT([[0.9, 0.2], [-0.2, 0.9]], 0.1, B=[[0.1], [0.2]])
        U = Zonotope(np.array([0.0]), np.array([[0.1]]))
        R = sys.reach(aux_start(), 0.5, input_set=U, zonotope_order=100)
        Z = sys.reach(Zonotope(aux_start()), 0.5, input_set=U, zonotope_order=100)
        self.assertIsInstance(R, ReachSetPolyZonotope)
        for P, Q in zip(R.time_point, Z.time_point, strict=True):
            np.testing.assert_allclose(P.interval().inf, Q.interval().inf, atol=1e-12)
            np.testing.assert_allclose(P.interval().sup, Q.interval().sup, atol=1e-12)

    def test_nonlinear_sys_dt_reach_post_and_output_set(self):
        # post is the first step of reach; output_set keeps the class
        sys = NonlinearSysDT(
            lambda x, u: [x[0] + 0.1 * x[1] + u[0], x[1] - 0.1 * cora.tensor.sin(x[0])],
            2,
            inputs=1,
            time_step=0.1,
        )
        U = Zonotope(np.array([0.0]), np.array([[0.01]]))
        R = sys.reach(initial_set=aux_start(), input_set=U, t_final=0.3)
        self.assertIsInstance(R, ReachSetPolyZonotope)
        self.assertIsInstance(R.error[1], Zonotope)
        nxt, err = sys.post(aux_start(), U)
        self.assertIsInstance(nxt, PolyZonotope)
        np.testing.assert_array_equal(nxt.generators, R.time_point[1].generators)
        np.testing.assert_array_equal(err.generators, R.error[1].generators)
        self.assertIsInstance(sys.output_set(R.time_point[1], U)[0], PolyZonotope)

    def test_refusals_name_the_operation(self):
        # another class: the operation it lacks; a zonotope-only algorithm: the ones that run
        box = Interval(np.zeros(2), np.ones(2))
        with self.assertRaisesRegex(NotSupported, "an Interval has no linear_map with an interval"):
            self.lin.reach(initial_set=box, t_final=0.2, time_step=0.05)
        with self.assertRaisesRegex(NotSupported, "an Ellipsoid has no"):
            self.lin.reach(initial_set=Ellipsoid(box), t_final=0.2, time_step=0.05)
        with self.assertRaisesRegex(NotSupported, "'from_start' propagates zonotopes only"):
            self.lin.reach(initial_set=aux_start(), t_final=0.2, alg="from_start", time_step=0.05)
        with self.assertRaisesRegex(NotSupported, "linear_step = coralean propagates zonotopes"):
            self.lin.reach(
                initial_set=aux_start(),
                t_final=0.2,
                time_step=0.05,
                linear_step="coralean",
            )


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
