"""test_hybrid_level_set - a location with a level set invariant and guard through the bindings.
"""

# Authors:       Claude Sonnet 5.5
# Written:       11-November-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Mark Wetzlinger
# CORA: hybridDynamics/@location/location.m
# CORA: hybridDynamics/@transition/transition.m
# CORA: hybridDynamics/@location/reach.m
# CORA: hybridDynamics/@location/guardIntersect_levelSet.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class LevelSetLocation(unittest.TestCase):
    # the invariant and the guard are level sets
    def test_parts(self):
        loc = particle()
        self.assertEqual(loc.dim, 2)
        self.assertEqual(loc.invariant.class_name, "LevelSet")
        self.assertEqual(loc.transitions[0].guard.class_name, "LevelSet")

    # the reach stops where the sets have left the disc
    def test_invariant_ends_reach(self):
        flow = cora.dynamics.NonlinearSys(lambda s: [cora.tensor.Expr(1.0), cora.tensor.Expr(0.0)], 2)
        HA = cora.dynamics.HybridAutomaton("disc", [cora.dynamics.Location("fly", disc(), [], flow)])
        X0 = cora.sets.Zonotope(np.array([-0.5, 0.0]), 0.05 * np.eye(2))
        R = HA.reach(X0, t_final=3.0, time_step=0.1)
        steps = len(R.branches[0].time_interval)
        self.assertTrue(15 <= steps <= 19)

    # the circle is crossed at x = 1: the branch beyond starts in a thin box around it
    def test_guard_is_enclosed(self):
        HA = cora.dynamics.HybridAutomaton("disc", [particle(), beyond()])
        X0 = cora.sets.Zonotope(np.array([-0.5, 0.0]), 0.05 * np.eye(2))
        R = HA.reach(X0, t_final=3.0, time_step=0.1)
        self.assertEqual(len(R.branches), 2)
        first = R.branches[1].time_point[0].interval()
        self.assertTrue(0.9 <= np.asarray(first.inf).ravel()[0] and np.asarray(first.sup).ravel()[0] <= 1.1)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def disc():
    """The unit disc x^2 + y^2 <= 1 as a level set."""
    x, y = cora.tensor.Expr.var(0), cora.tensor.Expr.var(1)
    return cora.sets.LevelSet(x * x + y * y - 1.0, 2, "<=")


def particle():
    """A particle that moves right at speed 1 inside the disc, with a circle as a guard."""
    x, y = cora.tensor.Expr.var(0), cora.tensor.Expr.var(1)
    circle = cora.sets.LevelSet(x * x + y * y - 1.0, 2, "==")
    flow = cora.dynamics.NonlinearSys(lambda s: [cora.tensor.Expr(1.0), cora.tensor.Expr(0.0)], 2)
    jump = cora.dynamics.Transition(circle, cora.dynamics.LinearReset(np.eye(2)), 1)
    return cora.dynamics.Location("fly", disc(), [jump], flow)


def beyond():
    """The whole space, where the particle goes on after the circle."""
    flow = cora.dynamics.NonlinearSys(lambda s: [cora.tensor.Expr(1.0), cora.tensor.Expr(0.0)], 2)
    return cora.dynamics.Location("beyond", cora.sets.LevelSet(cora.tensor.Expr(-1.0), 2, "<="), [], flow)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
