"""test_nonlinear_sys_reach_inner_sets - the inner approximations of NonlinearSys.reach

States of the inner sets that run backward in time into the initial set, the exact range of a
rotation, an input set, the outer sets beside the inner ones, one state, and the call forms:
keywords, the algorithm class and the refused options.
"""

# Authors:       Claude Sonnet 5.6
# Written:       01-January-2027
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contDynamics/@nonlinearSys/reachInner.m
# CORA: contDynamics/@nonlinearSys/private/priv_reachInnerScaling.m
# CORA: contDynamics/@nonlinearSys/private/priv_reachInnerProjection.m
# CORA: contDynamics/@nonlinearSys/private/priv_reachInnerParallelotope.m
# PROPERTY: contDynamics/@nonlinearSys/private/priv_reachInnerScaling.m
# PROPERTY: contDynamics/@nonlinearSys/private/priv_reachInnerProjection.m
# PROPERTY: contDynamics/@nonlinearSys/private/priv_reachInnerParallelotope.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import NonlinearSys, alg
from cora.errors import NotSupported, WrongValue
from cora.sets import Interval, Polytope, Zonotope


NAMES = ["inner_scaling", "inner_projection", "inner_parallelotope"]


def aux_brusselator(sign=1.0):
    return NonlinearSys(
        lambda x: [
            sign * (1 - 2 * x[0] + 1.5 * x[0] ** 2 * x[1]),
            sign * (x[0] - 1.5 * x[0] ** 2 * x[1]),
        ],
        2,
    )


def aux_box(lo, hi):
    return Polytope(Interval(np.array(lo, float), np.array(hi, float)))


class ReachInnerSets(unittest.TestCase):
    # every test runs on the Eigen backend
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_states_run_backward_into_the_initial_set(self):
        X0 = aux_box([0.9, 0.0], [1.0, 0.1])
        for name in NAMES:
            R = aux_brusselator().reach(initial_set=X0, t_final=0.4, alg=name, time_step=0.05)
            self.assertFalse(R.time_point[-1].representsa("emptySet"), name)
            self.assertEqual(len(R.outer_time_point), len(R.time_point))
            # points of the inner set, run backward, end in the initial set
            V = R.time_point[-1].rand_point(40, rng=cora.Rng(3))
            back = aux_brusselator(-1.0).simulate(initial_state=V, t_final=0.4, time_step=1e-3)
            end = np.asarray(back.points_at(back.num_steps - 1))
            self.assertTrue(np.all(np.asarray(X0.contains(end, "exact", 1e-7))), name)
            outer = R.outer_time_point[-1]
            self.assertTrue(np.all(np.asarray(outer.contains(V, "exact", 1e-9))), name)

    def test_a_rotation_gives_the_exact_range(self):
        sys = NonlinearSys(lambda x: [-x[1], x[0]], 2)
        X0 = aux_box([-0.1, -0.1], [0.1, 0.1])
        a = alg.InnerProjection(time_step=0.05, projections=True)
        R = sys.reach(initial_set=X0, t_final=0.6, alg=a)
        exact = 0.1 * (np.cos(0.6) + np.sin(0.6))
        np.testing.assert_allclose(np.asarray(R.time_point[-1].sup), [exact, exact], atol=1e-5)
        self.assertEqual(R.algorithm, "inner_projection")

    def test_an_input_set(self):
        # x' = -x + u: the states reached under every signal u in [-0.1, 0.1]
        sys = NonlinearSys(lambda x, u: [-x[0] + u[0]], 1, 1)
        U = Zonotope(np.array([0.0]), np.array([[0.1]]))
        R = sys.reach(
            initial_set=aux_box([0.5], [1.5]),
            input_set=U,
            t_final=0.5,
            alg="inner_parallelotope",
            time_step=0.1,
        )
        I = R.time_point[-1].interval()
        e = np.exp(-0.5)
        self.assertGreaterEqual(np.asarray(I.inf)[0], 0.5 * e + 0.1 * (1 - e) - 1e-9)
        self.assertLessEqual(np.asarray(I.sup)[0], 1.5 * e - 0.1 * (1 - e) + 1e-9)

    def test_refused_options(self):
        X0 = aux_box([0.9, 0.0], [1.0, 0.1])
        sys = aux_brusselator()
        with self.assertRaises(WrongValue):
            sys.reach(initial_set=X0, t_final=0.1, alg="inner_scaling", time_step=0.05,
                      contractor="box")  # fmt: skip
        with self.assertRaisesRegex(Exception, "taylm_order"):
            sys.reach(initial_set=X0, t_final=0.1, alg="inner_projection", time_step=0.05,
                      taylm_order=10)  # fmt: skip
        with self.assertRaises(NotSupported):
            sys.reach(
                initial_set=X0,
                input_set=Zonotope(np.array([0.0]), np.array([[0.1]])),
                t_final=0.1,
                alg="inner_projection",
                time_step=0.05,
            )


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------  END OF CODE  ----------------------------------------- #
