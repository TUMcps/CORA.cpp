"""test_isequal_display - isequal, == and display of systems, hybrid classes and level sets in Python
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Mark Wetzlinger, Matthias Althoff, Victor Gassmann
# CORA: hybridDynamics/@linearReset/isequal.m
# CORA: hybridDynamics/@linearReset/eq.m
# CORA: hybridDynamics/@linearReset/ne.m
# CORA: hybridDynamics/@nonlinearReset/isequal.m
# CORA: hybridDynamics/@nonlinearReset/eq.m
# CORA: hybridDynamics/@nonlinearReset/ne.m
# CORA: hybridDynamics/@transition/isequal.m
# CORA: hybridDynamics/@transition/eq.m
# CORA: hybridDynamics/@transition/ne.m
# CORA: hybridDynamics/@location/isequal.m
# CORA: hybridDynamics/@location/eq.m
# CORA: hybridDynamics/@location/ne.m
# CORA: hybridDynamics/@hybridAutomaton/isequal.m
# CORA: hybridDynamics/@hybridAutomaton/eq.m
# CORA: hybridDynamics/@hybridAutomaton/ne.m
# CORA: hybridDynamics/@parallelHybridAutomaton/isequal.m
# CORA: hybridDynamics/@parallelHybridAutomaton/eq.m
# CORA: hybridDynamics/@parallelHybridAutomaton/ne.m
# CORA: hybridDynamics/@transition/display.m
# CORA: hybridDynamics/@location/display.m
# CORA: hybridDynamics/@hybridAutomaton/display.m
# CORA: hybridDynamics/@parallelHybridAutomaton/display.m
# CORA: contDynamics/@nonlinearSys/isequal.m
# CORA: contDynamics/@nonlinearSys/eq.m
# CORA: contDynamics/@nonlinearSys/ne.m
# CORA: contSet/@levelSet/isequal.m
# CORA: contSet/@levelSet/compact_.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class IsequalAndDisplay(unittest.TestCase):
    def test_resets_and_automata(self):
        reset = cora.dynamics.LinearReset(np.array([[2.0]]))
        other = cora.dynamics.LinearReset(np.array([[3.0]]))
        self.assertTrue(reset == cora.dynamics.LinearReset(np.array([[2.0]])))
        self.assertTrue(reset != other)
        self.assertTrue(reset.isequal(other, tol=2.0))
        nonlinear = cora.dynamics.NonlinearReset(lambda x, u: [2 * x[0]], 1, 0, 1)
        self.assertTrue(nonlinear.isequal(reset) and reset.isequal(nonlinear))
        self.assertIn("x1+", str(nonlinear))
        # automata, their locations and transitions
        automaton = self.automaton(1.0)
        self.assertEqual(automaton, self.automaton(1.0))
        self.assertNotEqual(automaton, self.automaton(2.0))
        location = automaton.locations[0]
        self.assertEqual(location, self.automaton(1.0).locations[0])
        self.assertEqual(location.transitions[0], location.transitions[0])
        self.assertIn("go", str(location))
        self.assertIn("invariant", str(automaton))
        parallel = cora.dynamics.ParallelHybridAutomaton("p", [automaton], [[]])
        self.assertEqual(parallel, cora.dynamics.ParallelHybridAutomaton("q", [automaton], [[]]))
        self.assertIn("ParallelHybridAutomaton", repr(parallel))

    # equal and unequal functions
    def test_nonlinear_systems(self):
        sys = cora.dynamics.NonlinearSys(lambda x: [x[0] * (x[0] + 1)], 1)
        self.assertEqual(sys, cora.dynamics.NonlinearSys(lambda x: [x[0] * x[0] + x[0]], 1))
        self.assertNotEqual(sys, cora.dynamics.NonlinearSys(lambda x: [x[0]], 1))
        linear = cora.dynamics.LinearSys(np.array([[-2.0]]))
        self.assertTrue(cora.dynamics.NonlinearSys(lambda x: [-2 * x[0]], 1).isequal(linear))
        self.assertFalse(sys.isequal(linear))

    # equal level sets written differently
    def test_level_sets(self):
        v = cora.tensor.Expr.var(0)
        x = cora.sets.LevelSet([v, -1.0 * v], 1, ["<=", "<="])
        line = cora.sets.LevelSet(v, 1, "==")
        self.assertTrue(x.isequal(line))
        self.assertEqual(x, line)
        self.assertEqual(x.compact().num_equations, 1)

    def automaton(self, bound):
        guard = cora.sets.Polytope(np.array([[1.0]]), np.array([bound]))
        jump = cora.dynamics.Transition(guard, cora.dynamics.LinearReset(np.array([[1.0]])), 0, "go")
        flow = cora.dynamics.LinearSys(np.array([[-1.0]]))
        return cora.dynamics.HybridAutomaton("a", [cora.dynamics.Location("l", guard, [jump], flow)])


# ----------------------------------------  END OF CODE  ----------------------------------------- #
