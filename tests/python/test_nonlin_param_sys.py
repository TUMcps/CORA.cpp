"""test_nonlin_param_sys - nonlinear systems with uncertain parameters in Python

  STATED PROPERTY  every algorithm of reach holds the exact states of x' = -p x + u
  HAND       the sizes, the linearization, one member, the outputs, the estimate of a parameter
  ERROR      no parameters, an unknown kind of parameters
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: contDynamics/@nonlinParamSys/nonlinParamSys.m
# CORA: contDynamics/@nonlinParamSys/display.m
# CORA: contDynamics/@nonlinParamSys/estimateParameter.m
# CORA: contDynamics/@nonlinParamSys/getPrintSystemInfo.m
# CORA: contDynamics/@nonlinParamSys/getfcn.m
# CORA: contDynamics/@nonlinParamSys/initReach.m
# CORA: contDynamics/@nonlinParamSys/linearize.m
# CORA: contDynamics/@nonlinParamSys/post.m
# CORA: contDynamics/@nonlinParamSys/simulate.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class NonlinParamSys(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_the_sizes_and_a_member(self):
        sys = decay()
        self.assertEqual((sys.dim, sys.input_dim, sys.param_dim, sys.type, sys.has_output_equation),
                         (1, 1, 1, "constant", False))
        self.assertEqual(sys.joint.input_dim, 2)
        self.assertIn("NonlinParamSys", str(sys))
        self.assertEqual(sys.nonlinear_sys().dim, 2)
        self.assertEqual(sys.at([2.0]).dim, 1)
        with self.assertRaises(cora.errors.WrongValue):
            decay("sometimes")

    def test_reach_holds_the_exact_states(self):
        # both algorithms, for constant and varying parameters
        for kind in ("constant", "varying"):
            for alg in ("linearization", "param_linearization"):
                R = decay(kind).reach(initial_set=X0, input_set=U, parameter_set=P, t_final=0.5,
                                      alg=alg, time_step=0.05)
                for p, x in ((1.0, 0.9), (2.0, 1.1), (1.3, 1.0)):
                    self.assertTrue(R.time_point[-1].contains([exact(p, x, 0.5, 0.5)]), (kind, alg))
        with self.assertRaises(cora.errors.WrongValue):
            decay().reach(initial_set=X0, input_set=U, t_final=0.5, time_step=0.05)

    def test_the_steps_are_those_of_reach(self):
        # init_reach and post give the sets of reach
        sys = decay()
        R = sys.reach(initial_set=X0, input_set=U, parameter_set=P, t_final=0.1,
                      alg="param_linearization", time_step=0.05)
        first = sys.init_reach(X0, P, U, time_step=0.05)
        second = sys.post(first, P, U, time_step=0.05)
        np.testing.assert_array_equal(second.time_point.generators, R.time_point[-1].generators)
        self.assertEqual(second.error.shape, (1, 1))
        self.assertEqual(second.time_interval.dim, 1)

    def test_linearize_and_the_outputs(self):
        # x' = -p x + u at x = 1 with p in [1, 2]: A = -1.5 with the generator -0.5
        L = decay().linearize(X0, P, 1e-12, U)
        np.testing.assert_allclose(L.A.center, [[-1.5]])
        np.testing.assert_allclose(L.A.generators.ravel(), [-0.5])
        np.testing.assert_allclose(L.B.center, [[1.0]])
        np.testing.assert_allclose((L.x_star[0], L.u_star[0]), (1.0, 0.5), atol=1e-9)
        self.assertEqual(L.f0.dim, 1)
        # the output y = p x over x in [0.9, 1.1]
        sys = cora.dynamics.NonlinParamSys(lambda x, u, p: [-x[0]], dim=1, params=1,
                                           g=lambda x, u, p: [p[0] * x[0]], outputs=1)
        R = sys.reach(initial_set=X0, parameter_set=P, t_final=0.1, time_step=0.05)
        Y = sys.output_set(R, P, tensor_order_output=3)
        self.assertTrue(Y.time_point[0].contains([2.15]) and Y.time_point[0].contains([0.95]))

    def test_simulate_and_estimate(self):
        sys = decay()
        T = sys.simulate(initial_state=np.array([[1.0]]), input=np.array([0.5]),
                         parameter=np.array([1.3]), t_final=0.5)
        np.testing.assert_allclose(T.x[0, 0, -1, 0], exact(1.3, 1.0, 0.5, 0.5), atol=1e-6)
        R = sys.reach(initial_set=X0, input_set=U, parameter_set=P, t_final=0.5, time_step=0.05)
        S = sys.simulate_random(initial_set=X0, input_set=U, parameter_set=P, t_final=0.5,
                                num_samples=10)
        for x in np.asarray(S.x)[:, 0, -1]:
            self.assertTrue(R.time_point[-1].contains(x))
        # the parameter of the runs of x' = -p x
        free = cora.dynamics.NonlinParamSys(lambda x, u, p: [-p[0] * x[0]], dim=1, params=1)
        runs = free.at([1.3]).simulate(initial_state=np.array([[1.0], [2.0]]), t_final=1.0,
                                       time_step=0.05)
        np.testing.assert_allclose(free.estimate_parameter(runs, multi_step=True), [1.3], atol=1e-4)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def decay(kind="constant"):
    """x' = -p x + u."""
    return cora.dynamics.NonlinParamSys(lambda x, u, p: [-p[0] * x[0] + u[0]], dim=1, params=1,
                                        inputs=1, type=kind)


def exact(p, x, u, t):
    """The state at t from x for a constant parameter and input."""
    return np.exp(-p * t) * x + (1 - np.exp(-p * t)) * u / p


X0 = cora.sets.Zonotope(np.array([1.0]), np.array([[0.1]]))

U = cora.sets.Zonotope(np.array([0.5]), np.array([[0.1]]))

P = cora.sets.Interval(np.array([1.0]), np.array([2.0]))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
