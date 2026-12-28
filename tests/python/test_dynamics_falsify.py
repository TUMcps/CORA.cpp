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
        linear = cora.dynamics.LinearSysDT(np.array([[1.0, 0.1], [-0.1, 0.9]]), 0.1,
                                           B=np.array([[0.0], [0.1]]))

        def f(x, u):
            return [x[0] + 0.1 * x[1], x[1] - 0.1 * cora.tensor.sin(x[0]) + 0.1 * u[0]]

        discrete = cora.dynamics.NonlinearSysDT(f, dim=2, time_step=0.1, inputs=1)
        flow = cora.dynamics.NonlinearSys(
            lambda x, u: [x[1], -cora.tensor.sin(x[0]) + u[0]], dim=2, inputs=1)
        for sys, step in [(linear, {}), (discrete, {}), (flow, {"time_step": 0.1})]:
            r = sys.falsify([above(1.105)], X0, 2.0, input_set=U, **step)
            self.assertTrue(r.falsified)
            self.assertLess(r.robustness, 0)
            self.assertFalse(sys.falsify([above(6.0)], X0, 2.0, input_set=U, **step).falsified)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
