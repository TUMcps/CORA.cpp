"""test_nonlinear_sys_reach_inner_minkdiff - NonlinearSys.reach with inner_minkdiff in Python

The support functions of the inner sets of the jet engine and of a forced van der Pol oscillator as
MATLAB CORA computes them (R2024b, reachInner with algInner 'minkdiff'), the sets at the end of
the horizon lying in the outer sets of reach, states of the inner set that run backward in time into
the initial set, and the call forms: keywords, the problem class, the algorithm class, the name.
"""

# Authors:       Claude Sonnet 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Mark Wetzlinger
# CORA: contDynamics/@nonlinearSys/reachInner.m
# CORA: contDynamics/@nonlinearSys/private/priv_reachInnerMinkdiff.m
# CORA: contDynamics/@contDynamics/linReachInner.m
# PROPERTY: contDynamics/@nonlinearSys/reachInner.m
# PROPERTY: contDynamics/@nonlinearSys/private/priv_reachInnerMinkdiff.m
# PROPERTY: contDynamics/@contDynamics/linReachInner.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import NonlinearSys, ReachProblemPolytope, alg
from cora.errors import WrongValue
from cora.sets import Interval, Polytope, Zonotope


DIRS = np.array([[1, 0], [0, 1], [1, 1], [1, -1], [-1, 2], [0.3, -0.7]], float)
# the support function of the sets in DIRS, MATLAB CORA R2024b
JET_TP = [-0.0021571427579909707, 1.1231151092122236, 1.067779203314112, -0.99523036434633794,
          2.3015661243225587, -0.67583543946790026]  # fmt: skip
JET_TI = [0.013274851680708397, 1.1357869931724456, 1.0967735485199088, -0.99163351357218665,
          2.3105874309974279, -0.67589454178571073]  # fmt: skip
JET3_TP = [0.77946638098063892, 1.2572100038618674, 2.0206627215516066, -0.29979087980932106,
           1.7934063007792276, -0.52164016825878035]  # fmt: skip
JET3_TI = [0.80685748969450843, 1.2571506064542615, 2.0385476817112447, -0.25945557806855796,
           1.7933457404585349, -0.50436190052579388]  # fmt: skip
FVDP_TP = [2.0109656197830894, 0.6384329731175703, 2.5896532367838558, 1.4861744993754966,
           -0.67435431743114504, 0.24211220123865551]  # fmt: skip
FVDP_TI = [2.010901298016575, 0.67515269432316338, 2.6198192709663193, 1.4861284931300469,
           -0.59436118799682935, 0.24207504708747346]  # fmt: skip


def aux_support(S):
    return [float(np.squeeze(S.support_function(d))) for d in DIRS]


def aux_jet(sign=1.0):
    return NonlinearSys(
        lambda x: [
            sign * (-x[1] - 1.5 * x[0] ** 2 - 0.5 * x[0] ** 3 - 0.5),
            sign * (3 * x[0] - x[1]),
        ],
        2,
    )


def aux_start():
    return Polytope(Interval(np.array([0.9, 0.9]), np.array([1.1, 1.1])))


# the sets of CORA's reachInner with minkdiff (the forced system: U centered, see cora-differences)
class ReachInnerMinkdiff(unittest.TestCase):
    # every test runs on the Eigen backend
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_the_jet_engine_matches_matlab_cora(self):
        # keywords, tolerance 1e-9 on the support functions
        R = aux_jet().reach(initial_set=aux_start(), t_final=0.5, alg="inner_minkdiff", time_step=0.01)
        self.assertEqual(len(R.time_point), 51)
        self.assertEqual(len(R.time_interval), 50)
        np.testing.assert_allclose(aux_support(R.time_point[-1]), JET_TP, atol=1e-9)
        np.testing.assert_allclose(aux_support(R.time_interval[-1]), JET_TI, atol=1e-9)

    def test_tensor_order_3_matches_matlab_cora(self):
        # CORA fixes error_order = 1 and intermediate_order = 100 for the method
        R = aux_jet().reach(
            initial_set=aux_start(),
            t_final=0.1,
            alg="inner_minkdiff",
            time_step=0.01,
            tensor_order=3,
            error_order=1,
            intermediate_order=100,
        )
        np.testing.assert_allclose(aux_support(R.time_point[-1]), JET3_TP, atol=1e-9)
        np.testing.assert_allclose(aux_support(R.time_interval[-1]), JET3_TI, atol=1e-9)

    def test_a_forced_system_matches_matlab_cora(self):
        sys = NonlinearSys(lambda x, u: [x[1], (1 - x[0] ** 2) * x[1] - x[0] + u[0]], 2, 1)
        X0 = Polytope(Interval(np.array([1.35, 2.25]), np.array([1.45, 2.35])))
        U = Zonotope(np.array([0.1]), np.array([[0.02]]))
        R = sys.reach(initial_set=X0, input_set=U, t_final=0.4, time_step=0.01)
        np.testing.assert_allclose(aux_support(R.time_point[-1]), FVDP_TP, atol=1e-9)
        np.testing.assert_allclose(aux_support(R.time_interval[-1]), FVDP_TI, atol=1e-9)

    def test_the_inner_sets_are_in_the_outer_sets_and_run_backward_into_x0(self):
        # the problem class and the algorithm class; the default algorithm of a polytope
        problem = ReachProblemPolytope(initial_set=aux_start(), t_final=0.3)
        inner = aux_jet().reach(problem, alg.InnerMinkdiff(time_step=0.01))
        default = aux_jet().reach(problem, time_step=0.01)
        np.testing.assert_array_equal(inner.time_point[-1].vertices(), default.time_point[-1].vertices())
        outer = aux_jet().reach(
            initial_set=Zonotope(np.array([1.0, 1.0]), 0.1 * np.eye(2)), t_final=0.3, time_step=0.01
        )
        V = np.vstack(
            [inner.time_point[-1].vertices(), inner.time_point[-1].rand_point(20, rng=cora.Rng(4))]
        )
        self.assertTrue(np.all(outer.time_point[-1].contains(V, "exact", 1e-9)))
        # simulated backward for 0.3, the vertices land in X0
        back = aux_jet(-1.0).simulate(initial_state=V, t_final=0.3)
        landed = np.asarray(back.points()[-1])
        self.assertTrue(np.all(aux_start().contains(landed, "exact", 1e-6)))

    def test_refused_arguments(self):
        sys = aux_jet()
        with self.assertRaises(WrongValue):
            sys.reach(initial_set=aux_start(), t_final=0.1, alg="linearization", time_step=0.01)
        with self.assertRaises(WrongValue):
            sys.reach(initial_set=aux_start(), t_final=0.1, alg="inner_minkdiff", time_step=0.0)
        with self.assertRaises(WrongValue):
            sys.reach(
                initial_set=aux_start(),
                t_final=0.1,
                alg="inner_minkdiff",
                time_step=0.01,
                tensor_order=3,
            )


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
