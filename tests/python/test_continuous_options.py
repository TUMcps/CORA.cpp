"""test_continuous_options - splitting, conformance and random simulation options

Set splitting, DAE tensor_order 3, conform_gray, conform_rrt and the random simulations
"falsify" and "constrained".
"""

# Authors:       Claude Sonnet 5.6
# Written:       01-January-2027
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Mark Wetzlinger, Laura Luetzow
# CORA: contDynamics/@contDynamics/private/priv_select.m
# CORA: contDynamics/@nonlinDASys/private/priv_select.m
# CORA: contDynamics/@contDynamics/private/priv_conform_gray.m
# CORA: contDynamics/@contDynamics/private/priv_conform_RRT.m
# CORA: contDynamics/@contDynamics/private/priv_isconform_RRT.m
# CORA: contDynamics/@contDynamics/private/priv_simulateFalsify.m
# CORA: contDynamics/@contDynamics/private/priv_simulateConstrainedRandom.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


def brusselator():
    return cora.dynamics.NonlinearSys(
        lambda x: [1 - 2 * x[0] + 1.5 * x[0] * x[0] * x[1], x[0] - 1.5 * x[0] * x[0] * x[1]], 2)


class ContinuousOptions(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_linearization_split(self):
        X0 = cora.sets.Zonotope([1.0, 0.5], [[0.15, 0.0], [0.0, 0.15]])
        R = brusselator().reach(initial_set=X0, t_final=0.3, alg="linearization_split",
                                time_step=0.05, max_error=[4e-3, 4e-3])
        self.assertGreater(len(R.time_point), 7)

    # x' = y, 0 = y - x^2
    def test_dae_split_and_third_order(self):
        sys = cora.dynamics.NonlinDASys(lambda x, y, u: [y[0]],
                                        lambda x, y, u: [y[0] - x[0] * x[0]], 1, 0, 1)
        X0 = cora.sets.Zonotope([1.0], [[0.2]])
        R = sys.reach(initial_set=X0, t_final=0.2, y0_guess=[1.0], alg="dae_linearization_split",
                      time_step=0.02, max_error_x=[2e-3])
        self.assertGreater(len(R.time_point), 11)
        # the third derivatives enclose the state from 1.2
        third = sys.reach(initial_set=X0, t_final=0.2, y0_guess=[1.0], time_step=0.02,
                          tensor_order=3, error_order=10, intermediate_order=10)
        self.assertTrue(third.time_point[-1].contains(np.array([1.2 / (1 - 0.2 * 1.2)])))

    def test_conform_gray(self):
        sys = cora.dynamics.LinearSysDT([[0.5]], 1.0, B=[[1.0]])
        x = np.array([[0.0, 1.0, 1.5, 1.75, 1.875]]).reshape(1, 1, 5, 1)
        suite = cora.dynamics.Trajectory(u=np.ones((1, 5, 1)), x=x, y=x, time_step=1.0)
        X0 = cora.sets.Zonotope([0.0], [[0.1]])
        U = cora.sets.Zonotope([-1.0], [[0.1]])
        # the centers move to the measured states
        p, result, evaluations = cora.dynamics.conform_gray(sys, suite, X0, U, 4.0, type="graySeq")
        self.assertEqual(len(p), 2)
        self.assertTrue(result.feasible)
        self.assertGreater(evaluations, 1)

    def test_conform_rrt(self):
        sys = cora.dynamics.NonlinearSys(lambda x, u: [-1 * x[0] + u[0]], 1, 1)
        t = 0.1 * np.arange(5)
        x = np.stack([w + (1 - w) * np.exp(-t) for w in (-0.5, 0.5)]).reshape(1, 2, 5, 1)
        suite = cora.dynamics.Trajectory(x=x, time_step=0.1)
        X0 = cora.sets.Zonotope([1.0], [[0.01]])
        U = cora.sets.Zonotope([0.0], [[0.1]])
        # the input set of the model is too small for the reference
        self.assertFalse(cora.dynamics.isconform_rrt(sys, suite, X0, U).conform)
        r = cora.dynamics.conform_rrt(sys, suite, X0, U, increment=[0.1], increment_index=[0])
        self.assertTrue(r.feasible)
        self.assertTrue(cora.dynamics.isconform_rrt(sys, suite, X0, r.sets.input_set).conform)

    def test_simulate_random_falsify_and_constrained(self):
        X0 = cora.sets.Zonotope([1.0], [[0.1]])
        U = cora.sets.Zonotope([0.0], [[0.5]])
        sys = cora.dynamics.LinearSys([[-1.0]], [[1.0]])
        traj = sys.simulate_random(initial_set=X0, input_set=U, t_final=1.0, alg="falsify",
                                   num_samples=4)
        last = np.asarray(traj.points_at(traj.num_steps - 1))
        e = np.exp(-1.0)
        self.assertAlmostEqual(last.max(), 1.1 * e + 0.5 * (1 - e), places=3)
        dt = cora.dynamics.LinearSysDT([[0.5]], 1.0, B=[[1.0]])
        target = cora.sets.Zonotope([0.0], [[0.5]])
        runs = dt.simulate_random(X0, [target, target], cora.sets.Zonotope([0.0], [[2.0]]), 3)
        self.assertEqual(np.asarray(runs.x).shape[0], 3)


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------  END OF CODE  ----------------------------------------- #
