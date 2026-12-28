"""test_lin_param_sys - LinParamSys in Python: reach of a damped oscillator through the bindings.
"""

# Authors:       Claude Opus 5.5
# Written:       09-November-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
# CORA: contDynamics/@linParamSys/linParamSys.m
# CORA: contDynamics/@linParamSys/initReach.m
# CORA: contDynamics/@linParamSys/post.m
# CORA: contDynamics/@contDynamics/reach.m
# CORA: contDynamics/@linParamSys/errorSolution.m
# CORA: contDynamics/@linParamSys/getfcn.m
# CORA: contDynamics/@linParamSys/initReach_inputDependence.m
# CORA: contDynamics/@linParamSys/simulate.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class LinParamSys(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_reach_holds_the_nominal_solution(self):
        # the nominal solution stays in the time-point sets
        for kind in ("constant", "varying"):
            R = oscillator(kind).reach(initial_set=X0, input_set=U, t_final=1.0, time_step=0.05,
                                       taylor_terms=6, intermediate_terms=3, zonotope_order=20)
            self.assertEqual(len(R.time_interval), 20)
            for k in range(1, 21):
                self.assertTrue(R.time_point[k].contains(nominal(0.05 * k)), k)

    def test_members_and_steps(self):
        # one matrix of the set, and runs of random ones inside the reachable set
        sys = oscillator()
        np.testing.assert_allclose(sys.at([1.0]).A, [[-0.9, 2.0], [-2.0, -0.9]])
        T = sys.simulate(initial_state=np.array([[1.0, 0.5]]), input=np.array([0.05]),
                         parameter=np.array([0.0]), t_final=1.0)
        np.testing.assert_allclose(T.x[0, 0, -1], nominal(1.0), atol=1e-9)
        R = sys.reach(initial_set=X0, input_set=U, t_final=1.0, time_step=0.05)
        S = sys.simulate_random(initial_set=X0, input_set=U, t_final=1.0, num_samples=5)
        for x in np.asarray(S.x)[:, 0, -1]:
            self.assertTrue(R.time_point[-1].contains(x))
        # what an input set adds in a step, and a constant input tied to the matrix
        V = cora.sets.Zonotope(np.zeros(2), 0.1 * np.eye(2))
        self.assertTrue(sys.error_solution(V, time_step=0.1).contains([0.0095, 0.0]))
        u = cora.sets.Zonotope(np.zeros(2), np.array([[0.1, 0.0]]))
        over, end = sys.init_reach_input_dependence(X0, U, u, time_step=0.1)
        self.assertEqual((over.dim, end.dim), (2, 2))

    def test_wrong_input_is_refused(self):
        with self.assertRaises(cora.errors.WrongValue):
            oscillator().reach(initial_set=X0, t_final=1.0, time_step=0.05, intermediate_terms=9)
        self.assertEqual(oscillator().type, "constant")
        with self.assertRaises(cora.errors.WrongValue):
            oscillator("varParam")
        self.assertEqual(oscillator().dim, 2)

    def test_the_systems_are_dynamics_of_their_time(self):
        # continuous time: a ContDynamics, the sizes from the base
        sys = oscillator()
        self.assertIsInstance(sys, cora.dynamics.ContDynamics)
        self.assertIsInstance(sys, cora.dynamics.Dynamics)
        self.assertEqual((sys.name, sys.input_dim, sys.output_dim), ("LinParamSys", 1, 2))
        # discrete time: a DiscDynamics with its sampling time, not a ContDynamics
        dt = cora.dynamics.LinearSysDT(np.eye(2) * 0.5, 0.1)
        self.assertIsInstance(dt, cora.dynamics.DiscDynamics)
        self.assertNotIsInstance(dt, cora.dynamics.ContDynamics)
        self.assertEqual((dt.time_step, dt.dim, dt.name), (0.1, 2, "LinearSysDT"))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def oscillator(kind="constant"):
    """x' = A x + B u + c, A in [-1 2; -2 -1] +- 0.1 I."""
    A = cora.sets.Zonotope.matrix(np.array([[-1.0, 2.0], [-2.0, -1.0]]),
                             np.array([[[0.1, 0.0], [0.0, 0.1]]]))
    return cora.dynamics.LinParamSys(A, np.array([[0.0], [1.0]]), np.array([0.5, 0.0]), kind)


def nominal(t):
    """The state at t from the center of X0 under the center matrix and the center input."""
    M = np.zeros((3, 3))
    M[:2, :2] = [[-1.0, 2.0], [-2.0, -1.0]]
    M[:2, 2] = [0.5, 0.05]
    term, total = np.eye(3), np.eye(3)
    for i in range(1, 40):
        # the Taylor series of e^{M t}, converged long before
        term = term @ (M * t) / i
        total = total + term
    return (total @ np.array([1.0, 0.5, 1.0]))[:2]


X0 = cora.sets.Zonotope(np.array([1.0, 0.5]), np.array([[0.05, 0.0], [0.0, 0.05]]))

U = cora.sets.Zonotope(np.array([0.05]), np.array([[0.25]]))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
