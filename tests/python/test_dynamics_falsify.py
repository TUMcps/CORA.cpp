"""test_dynamics_falsify - falsify of LinearSysDT, NonlinearSysDT and NonlinearSys in Python.

The bindings forward: each system violates a bound it reaches, confirmed by its own steps, and not
one far away.
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contDynamics/@linearSysDT/falsify.m
# CORA: contDynamics/@nonlinearSys/falsify.m
# CORA: contDynamics/@nonlinearSysDT/falsify.m
# CORA: hybridDynamics/@hybridAutomaton/falsify.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Falsify(unittest.TestCase):
    def test_three_systems(self):
        X0 = cora.sets.Zonotope(np.array([1.0, 0.0]), 0.1 * np.eye(2))
        U = cora.sets.Zonotope(np.zeros(1), np.eye(1))

        def above(bound):
            box = cora.sets.Interval(np.array([bound, -100.0]), np.array([100.0, 100.0]))
            return cora.specification.Specification.unsafe_set(box)

        # one system of each kind
        A, B = np.array([[1.0, 0.1], [-0.1, 0.9]]), np.array([[0.0], [0.1]])
        linear = cora.dynamics.LinearSysDT(A, 0.1, B=B)

        # the same dynamics as a map and as a flow
        def f(x, u):
            return [x[0] + 0.1 * x[1], x[1] - 0.1 * cora.tensor.sin(x[0]) + 0.1 * u[0]]

        discrete = cora.dynamics.NonlinearSysDT(f, dim=2, time_step=0.1, inputs=1)
        flow = cora.dynamics.NonlinearSys(lambda x, u: [x[1], -cora.tensor.sin(x[0]) + u[0]], dim=2, inputs=1)
        # every system violates the near bound and not the far one
        for sys, step in [(linear, {}), (discrete, {}), (flow, {"time_step": 0.1})]:
            r = sys.falsify([above(1.105)], X0, 2.0, input_set=U, **step)
            self.assertTrue(r.falsified)
            self.assertLess(r.robustness, 0)
            self.assertFalse(sys.falsify([above(6.0)], X0, 2.0, input_set=U, **step).falsified)

    def test_algorithms_and_black_box(self):
        X0 = cora.sets.Zonotope(np.array([1.0, 0.0]), 0.1 * np.eye(2))
        U = cora.sets.Zonotope(np.zeros(1), np.eye(1))
        box = cora.sets.Interval(np.array([1.1, -100.0]), np.array([100.0, 100.0]))
        spec = [cora.specification.Specification.unsafe_set(box)]
        A, B = np.array([[1.0, 0.1], [-0.1, 0.9]]), np.array([[0.0], [0.1]])
        sys = cora.dynamics.LinearSysDT(A, 0.1, B=B)

        def simulate(x0, u):
            x, u = [np.asarray(x0)], np.asarray(u)
            for k in range(20):
                x.append(A @ x[-1] + B @ u[k * len(u) // 20])
            return cora.dynamics.Trajectory(None, np.array(x), None, 0.1 * np.arange(21))

        # the system's own algorithms, then the black box
        for name in ["multi_opt", "monte_carlo", "koopman"]:
            r = sys.falsify(spec, X0, 2.0, input_set=U, algorithm=name, max_time=20)
            self.assertTrue(r.falsified, name)
        for name in ["monte_carlo", "koopman"]:
            r = cora.dynamics.falsify(simulate, spec, X0, 2.0, input_set=U, algorithm=name, max_time=20)
            self.assertTrue(r.falsified, name)
        with self.assertRaises(cora.errors.NotSupported):
            cora.dynamics.falsify(simulate, spec, X0, 2.0, algorithm="single_opt")

    def test_hybrid_automaton(self):
        floor = cora.sets.Polytope(np.array([[-1.0, 0.0]]), np.array([0.0]))
        row = np.array([[1.0, 0.0]])
        guard = cora.sets.Polytope(row[:, ::-1], np.zeros(1), row, np.zeros(1))
        # the bounce with the restitution 0.75
        bounce = cora.dynamics.LinearReset(np.array([[1.0, 0.0], [0.0, -0.75]]))
        flow = cora.dynamics.LinearSys(np.array([[0.0, 1.0], [0.0, 0.0]]), np.zeros((2, 1)))
        fall = cora.dynamics.Location(
            "fall", floor, [cora.dynamics.Transition(guard, bounce, 0)], flow, np.array([0.0, -9.81])
        )
        ball = cora.dynamics.HybridAutomaton("ball", [fall])
        X0 = cora.sets.Zonotope(np.array([1.1, 0.0]), np.array([[0.1, 0.0]]))
        box = cora.sets.Interval(np.array([0.5, -100.0]), np.array([100.0, 100.0]))
        spec = cora.specification.Specification.unsafe_set(box).with_time(0.7, 1.5)
        U = cora.sets.Zonotope(np.zeros(1), np.zeros((0, 1)))
        self.assertTrue(ball.falsify([spec], X0, 1.5, input_set=U).falsified)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
