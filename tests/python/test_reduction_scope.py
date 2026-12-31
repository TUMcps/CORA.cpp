"""test_reduction_scope - the reduction inside reach, by another method or an own function

Run: python3 -m unittest discover -s tests/python"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import (
    HybridAutomaton,
    LinearReset,
    LinearSys,
    Location,
    NonlinearSys,
    ReachProblem,
    Transition,
    alg,
)
from cora.sets import Polytope, Zonotope


def box(Z, order):
    """The box around Z."""
    return Z.interval().zonotope()


def linear():
    """A damped oscillator with an input set, whose reach reduces the sets."""
    sys = LinearSys(np.array([[-0.1, -2.0], [2.0, -0.1]]), np.eye(2))
    problem = ReachProblem(initial_set=Zonotope([1.0, 1.0], 0.1 * np.eye(2)), t_final=1.0,
                           input_set=Zonotope([0.0, 0.0], 0.02 * np.eye(2)))
    return sys, problem, alg.Standard(time_step=0.05, zonotope_order=3)


def reach_along_the_diagonal(R):
    """How far the last set reaches along (1, 1), where a box is wider than what it holds."""
    return float(R.time_point[-1].support_function(np.array([1.0, 1.0])))


class ReductionScope(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_an_own_function_in_reach(self):
        sys, problem, a = linear()
        calls = []

        def counted(Z, order):
            calls.append(order)
            return box(Z, order)

        usual = sys.reach(problem, a)
        with cora.reduction(counted):
            own = sys.reach(problem, a)
        # it ran, the result says so, and the runs outside are as before
        self.assertTrue(calls and set(calls) == {3})
        self.assertTrue(usual.proven)
        self.assertEqual((usual.trusted, own.proven, own.trusted), ("", False, "counted"))
        self.assertGreater(reach_along_the_diagonal(own), reach_along_the_diagonal(usual) + 1e-3)
        again = sys.reach(problem, a)
        self.assertTrue(again.proven)
        np.testing.assert_array_equal(again.time_point[-1].generators, usual.time_point[-1].generators)

    def test_a_method_of_the_library(self):
        # girard by name is the default with its proof; pca gives other numbers, without one
        sys, problem, a = linear()
        usual = sys.reach(problem, a)
        with cora.reduction(box), cora.reduction("girard"):
            same = sys.reach(problem, a)
        self.assertEqual((same.proven, same.trusted), (True, ""))
        np.testing.assert_array_equal(same.time_point[-1].generators, usual.time_point[-1].generators)
        with cora.reduction("pca"):
            other = sys.reach(problem, a)
        self.assertEqual((other.proven, other.trusted), (False, ""))
        self.assertFalse(np.array_equal(other.time_point[-1].generators, usual.time_point[-1].generators))
        # both hold simulated runs
        for R in (usual, other):
            self.assertTrue(np.all(R.time_point[-1].contains(np.asarray(R.time_point[-1].center))))

    def test_a_nonlinear_system(self):
        sys = NonlinearSys(lambda x, u: [x[1], (1 - x[0] ** 2) * x[1] - x[0]], 2, 1)
        problem = ReachProblem(initial_set=Zonotope([1.4, 2.4], 0.05 * np.eye(2)), t_final=0.1)
        a = alg.Linearization(time_step=0.02, taylor_terms=4, zonotope_order=2, tensor_order=2)
        calls = []
        with cora.reduction(lambda Z, order: calls.append(order) or box(Z, order)):
            R = sys.reach(problem, a)
        self.assertTrue(calls)
        self.assertEqual((R.proven, R.trusted), (False, "<lambda>"))

    def test_a_hybrid_automaton(self):
        # one location without a jump, on the proven path and off it
        sys, problem, _ = linear()
        everywhere = Polytope(np.array([[1.0, 0.0]]), np.array([100.0]))
        never = Polytope(np.zeros((0, 2)), np.zeros(0), np.array([[1.0, 0.0]]), np.array([50.0]))
        only = Location("only", everywhere, [Transition(never, LinearReset(np.eye(2)), 0)], sys)
        HA = HybridAutomaton("one location", [only])
        options = {"t_final": 1.0, "time_step": 0.05, "input_set": problem.input_set,
                   "flow": alg.Standard(time_step=0.05, zonotope_order=3)}
        usual = HA.reach(problem.initial_set, **options)
        calls = []
        with cora.reduction(lambda Z, order: calls.append(order) or box(Z, order)):
            own = HA.reach(problem.initial_set, **options)
        self.assertTrue(calls)
        self.assertEqual((usual.trusted, own.proven, own.trusted), ("", False, "<lambda>"))

    def test_a_run_that_it_did_not_serve(self):
        # wrapping_free reduces nothing: a warning, no trust, the proof as without the scope
        sys, problem, _ = linear()
        a = alg.WrappingFree(time_step=0.05)
        usual = sys.reach(problem, a)
        with self.assertWarnsRegex(cora.CORAWarning, "was not used"), cora.reduction(box):
            R = sys.reach(problem, a)
        self.assertEqual((R.proven, R.trusted), (usual.proven, ""))

    def test_an_own_one_may_reduce_itself(self):
        # inside it the scope is off: no endless recursion
        Z = Zonotope([0.0, 0.0], np.arange(1.0, 13.0).reshape(6, 2))
        with cora.reduction(lambda Z, order: Z.reduce(1)):
            np.testing.assert_array_equal(Z.reduce(2).generators.shape, (2, 2))
        self.assertEqual(Z.reduce(2).generators.shape, (4, 2))

    def test_refused(self):
        Z = Zonotope([0.0, 0.0], np.arange(1.0, 13.0).reshape(6, 2))
        for bad, text in [("girad", "girard"), ("adaptive", "order"), (3, "function")]:
            with self.assertRaisesRegex(ValueError, text), cora.reduction(bad):
                pass
        # too many generators, no zonotope, an error of its own; the scope ends all the same
        with cora.reduction(lambda Z: Z), self.assertRaisesRegex(ValueError, "generators"):
            Z.reduce(1)
        with cora.reduction(lambda Z: None), self.assertRaisesRegex(ValueError, "Zonotope"):
            Z.reduce(1)
        with self.assertRaises(ZeroDivisionError), cora.reduction(lambda Z: 1 / 0):
            Z.reduce(1)
        self.assertEqual(cora.settings()["reduction"].value, "girard")
        # nested scopes, the inner one first
        with cora.reduction("pca"):
            with cora.reduction("scott"):
                self.assertEqual(cora.settings()["reduction"].value, "scott")
            self.assertEqual(cora.settings()["reduction"].value, "pca")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
