"""test_hybrid_automaton_verify - HybridAutomaton verify in Python.

The bindings forward: the bouncing ball stays below 1.3 and does not stay below 0.5, alone and as
the one component of a parallel automaton.
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Benedikt Seidl
# CORA: hybridDynamics/@hybridDynamics/verify.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


def aux_ball():
    """The ball on the floor x >= 0 with the restitution 0.75."""
    floor = cora.sets.Polytope(np.array([[-1.0, 0.0]]), np.array([0.0]))
    guard = cora.sets.Polytope(np.array([[0.0, 1.0]]), np.array([0.0]), np.array([[1.0, 0.0]]),
                               np.array([0.0]))
    bounce = cora.dynamics.LinearReset(np.array([[1.0, 0.0], [0.0, -0.75]]))
    flow = cora.dynamics.LinearSys(np.array([[0.0, 1.0], [0.0, 0.0]]), np.zeros((2, 1)))
    fall = cora.dynamics.Location("fall", floor, [cora.dynamics.Transition(guard, bounce, 0)],
                                  flow, np.array([0.0, -9.81]))
    return cora.dynamics.HybridAutomaton("ball", [fall])


class Verify(unittest.TestCase):
    def test_verdicts(self):
        x = cora.specification.StlExpr.variables("x", 2)
        X0 = cora.sets.Zonotope(np.array([1.1, 0.0]), np.array([[0.1, 0.0]]))
        below = (x[0] < 1.3).globally(cora.specification.StlInterval(0, 1.4))
        low = (x[0] < 0.5).globally(cora.specification.StlInterval(0, 1.4))
        # the ball alone, then as a parallel automaton
        ball = aux_ball()
        self.assertTrue(ball.verify(below, X0, 1.5, 0.02))
        self.assertFalse(ball.verify(low, X0, 1.5, 0.02))
        both = cora.dynamics.ParallelHybridAutomaton("balls", [ball],
                                             [[cora.dynamics.InputBind(-1, 0)]])
        U = cora.sets.Zonotope(np.zeros(1), np.zeros((0, 1)))
        self.assertTrue(both.verify(below, X0, 1.5, 0.02, [0], input_set=U))
        self.assertFalse(both.verify(low, X0, 1.5, 0.02, [0], input_set=U))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
