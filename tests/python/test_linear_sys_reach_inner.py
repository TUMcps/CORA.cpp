"""test_linear_sys_reach_inner - LinearSys.reach with alg="inner" in Python: an inner approximation

CORA's stored set of its unit test, points that run backward into the initial set, and the sets
inside the outer approximation of the same steps.
"""

# Authors:       Claude Sonnet 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contDynamics/@linearSys/reachInner.m
# PROPERTY: contDynamics/@linearSys/reachInner.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


A5 = np.array(
    [
        [-1, -4, 0, 0, 0],
        [4, -1, 0, 0, 0],
        [0, 0, -3, 1, 0],
        [0, 0, -1, -3, 0],
        [0, 0, 0, 0, -2],
    ],
    float,
)


def expm(M):
    """The matrix exponential by scaling and squaring of a Taylor series."""
    X, term = np.eye(len(M)), np.eye(len(M))
    for i in range(1, 25):
        term = term @ (M / 1024) / i
        X = X + term
    return np.linalg.matrix_power(X, 1024)


class ReachInner(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_the_set_matches_the_stored_one_of_cora(self):
        # 1. CORA's unit test: the five-dimensional system, order 20, the box of the set at t = 1
        sys = cora.dynamics.LinearSys(A5, np.eye(5))
        X0 = cora.sets.Zonotope(np.ones(5), 0.1 * np.eye(5))
        R = sys.reach(X0, time_step=0.02, t_final=1.0, alg="inner", zonotope_order=20)
        self.assertEqual((len(R.time_interval), len(R.time_point)), (0, 51))
        box = R.time_point[-1].interval()
        # 2. the lower bounds of the box, then the upper ones
        np.testing.assert_allclose(
            box.inf,
            [
                -0.013937383819512,
                -0.570761541921580,
                0.061914997162599,
                -0.021873749737811,
                0.121801754912951,
            ],
            atol=1e-12,
        )
        # 3. the upper bounds
        np.testing.assert_allclose(
            box.sup,
            [
                0.089837441984412,
                -0.466986716117656,
                0.075673885420954,
                -0.008114861479455,
                0.148868811560274,
            ],
            atol=1e-12,
        )

    def test_points_run_backward_into_the_initial_set(self):
        # 1. a reduction at every step, and the extreme points of the last set run backward
        sys = cora.dynamics.LinearSys(A5, np.eye(5))
        X0 = cora.sets.Zonotope(np.ones(5), 0.1 * np.eye(5))
        R = sys.reach(
            X0,
            time_step=0.1,
            t_final=1.0,
            alg="inner",
            zonotope_order=1,
            reduction_technique="yang",
        )
        x = R.time_point[-1].rand_point(40, "extreme", rng=cora.Rng(3))
        back = expm(-A5)
        for p in x @ back.T:
            self.assertTrue(np.all(X0.contains(p, "exact", 1e-4)))

    def test_the_inner_set_lies_in_the_outer_one(self):
        # 1. one system with an input, the inner and the outer sets of the same steps
        sys = cora.dynamics.LinearSys(np.array([[-1.0, -4.0], [4.0, -1.0]]), np.array([[1.0], [0.5]]))
        X0 = cora.sets.Zonotope(np.ones(2), 0.1 * np.eye(2))
        U = cora.sets.Zonotope(np.array([0.5]), np.array([[0.2]]))
        inner = sys.reach(X0, time_step=0.01, t_final=1.0, alg="inner", zonotope_order=20, input_set=U)
        outer = sys.reach(
            X0, time_step=0.01, t_final=1.0, alg="standard", taylor_terms=5, zonotope_order=20, input_set=U
        )
        # 2. the extreme points of the inner set lie in the outer set of the step
        rng = cora.Rng(5)
        for k in range(0, 101, 10):
            for p in inner.time_point[k].rand_point(10, "extreme", rng=rng):
                self.assertTrue(np.all(outer.time_point[k].contains(p, "exact", 1e-9)))

    def test_a_technique_that_is_not_offered_is_refused(self):
        sys = cora.dynamics.LinearSys(A5, np.eye(5))
        X0 = cora.sets.Zonotope(np.ones(5), 0.1 * np.eye(5))
        with self.assertRaises(cora.errors.WrongValue):
            sys.reach(X0, time_step=0.1, t_final=1.0, alg="inner", reduction_technique="boxLP")

    def test_an_own_technique(self):
        @cora.register(cora.sets.Zonotope.reduce_under_approx, "inner_first", guarantee="inner", replace=True)
        def inner_first(Z, order):
            return cora.sets.Zonotope(Z.center, Z.generators[:2])
        # with an output, so that the name survives the output map
        sys = cora.dynamics.LinearSys(np.array([[-1.0, -4.0], [4.0, -1.0]]), np.eye(2), C=np.eye(2) * 2)
        X0 = cora.sets.Zonotope(np.ones(2), 0.1 * np.eye(2))
        U = cora.sets.Zonotope(np.zeros(2), 0.2 * np.eye(2))
        options = {"time_step": 0.1, "t_final": 1.0, "alg": "inner", "zonotope_order": 1, "input_set": U}
        R = sys.reach(X0, reduction_technique="inner_first", **options)
        self.assertEqual((R.proven, R.trusted), (False, "inner_first"))
        self.assertEqual(sys.reach(X0, reduction_technique="yang", **options).trusted, "")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
