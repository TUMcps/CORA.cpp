"""test_parallel_hybrid_automaton - parallel hybrid automata and the compositions of resets

Transitions, simulate_random of hybrid automata and the Python side of the classes.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.6
# Written:       17-December-2026
# Last update:   01-January-2027
# Reviewed:      ---

# CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger, Maximilian Perschl
# CORA: hybridDynamics/@linearReset/eye.m
# CORA: hybridDynamics/@linearReset/lift.m
# CORA: hybridDynamics/@linearReset/synchronize.m
# CORA: hybridDynamics/@linearReset/resolve.m
# CORA: hybridDynamics/@linearReset/nonlinearReset.m
# CORA: hybridDynamics/@nonlinearReset/nonlinearReset.m
# CORA: hybridDynamics/@nonlinearReset/evaluate.m
# CORA: hybridDynamics/@nonlinearReset/derivatives.m
# CORA: hybridDynamics/@nonlinearReset/lift.m
# CORA: hybridDynamics/@nonlinearReset/synchronize.m
# CORA: hybridDynamics/@nonlinearReset/resolve.m
# CORA: hybridDynamics/@transition/lift.m
# CORA: hybridDynamics/@transition/synchronize.m
# CORA: hybridDynamics/@parallelHybridAutomaton/parallelHybridAutomaton.m
# CORA: hybridDynamics/@parallelHybridAutomaton/locationProduct.m
# CORA: hybridDynamics/@parallelHybridAutomaton/mergeFlows.m
# CORA: hybridDynamics/@parallelHybridAutomaton/mergeInvariants.m
# CORA: hybridDynamics/@parallelHybridAutomaton/mergeTransitionSets.m
# CORA: hybridDynamics/@parallelHybridAutomaton/reach.m
# CORA: hybridDynamics/@parallelHybridAutomaton/private/priv_instantTransition.m
# CORA: hybridDynamics/@parallelHybridAutomaton/simulate.m
# CORA: hybridDynamics/@parallelHybridAutomaton/simulateRandom.m
# CORA: hybridDynamics/@hybridAutomaton/simulateRandom.m
# CORA: hybridDynamics/@location/instantReset.m
# CORA: hybridDynamics/@location/simulate.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import math
import unittest

import cora
import numpy as np


D = cora.dynamics
S = cora.sets


def half(a, b):
    """The polytope a x <= b of one row."""
    return S.Polytope(np.array([a], dtype=float), np.array([b], dtype=float))


def plane(a, b):
    """The hyperplane a x = b, a guard of the method zonoGirard."""
    # no inequality, one equality
    return S.Polytope(np.zeros((0, len(a))), np.zeros(0), np.array([a], dtype=float),
                      np.array([b], dtype=float))


def thermostats():
    """Two thermostats: B reads the state of A, A the global input 0."""
    ident = D.LinearReset(np.eye(1))
    # A reads the global input 0
    A = D.HybridAutomaton("A", [
        D.Location("on", half([1.0], 2.0), [D.Transition(plane([1.0], 2.0), ident, 1)],
                   D.LinearSys(np.array([[-1.0]]), np.array([[1.0]])), np.array([3.0])),
        D.Location("off", half([-1.0], -1.0), [D.Transition(plane([1.0], 1.0), ident, 0)],
                   D.LinearSys(np.array([[-1.0]])))])
    # B reads the state of A through its input
    B = D.HybridAutomaton("B", [
        D.Location("on", half([1.0], 3.0), [D.Transition(plane([1.0], 3.0), ident, 1)],
                   D.LinearSys(np.array([[-1.0]]), np.array([[0.5]])), np.array([4.0])),
        D.Location("off", half([-1.0], -1.5), [D.Transition(plane([1.0], 1.5), ident, 0)],
                   D.LinearSys(np.array([[-0.5]]), np.array([[0.5]])))])
    return D.ParallelHybridAutomaton("thermostats", [A, B],
                                     [[D.InputBind(-1, 0)], [D.InputBind(0, 0)]])


class Resets(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_linear_compositions(self):
        rng = np.random.default_rng(3)
        I = D.LinearReset.eye(2, 1)
        x = rng.uniform(-1, 1, 2)
        np.testing.assert_allclose(I.evaluate(x), x)
        r = D.LinearReset(rng.uniform(-1, 1, (2, 2)), rng.uniform(-1, 1, (2, 1)), rng.uniform(-1, 1, 2))
        # lifted into states 3 and 1 of four, the others kept
        lifted = r.lift(4, 2, [3, 1], [0], True)
        x = rng.uniform(-1, 1, 4)
        direct = r.evaluate(np.array([x[3], x[1]]))
        zero_u = lifted.evaluate(x)
        np.testing.assert_allclose(zero_u[[3, 1]], direct, atol=1e-12)
        np.testing.assert_allclose(zero_u[[0, 2]], x[[0, 2]])
        # synchronized with state 2 kept, then resolved through an output of the joint state
        sync = D.LinearReset.synchronize([r.lift(3, 1, [0, 1], [0], False)], [2])
        np.testing.assert_allclose(sync.evaluate(np.array([0.1, 0.2, 0.3]))[2], 0.3)
        res = sync.resolve([np.array([[0.0, 0.0, 2.0]])], [[D.InputBind(0, 0)]])
        self.assertIsNone(res.B)
        self.assertEqual(r.nonlinear_reset().post_state_dim, 2)

    def test_nonlinear_reset(self):
        f = D.NonlinearReset(lambda x, u: [x[0] * x[1] + u[0], cora.tensor.sin(x[0])], 2, 1, 2)
        np.testing.assert_allclose(f.evaluate(np.array([0.5, 2.0]), u=np.array([1.0])),
                                   [2.0, math.sin(0.5)])
        # the set image holds the images of random points
        Z = S.Zonotope(np.array([0.5, 0.5]), np.array([[0.1, 0.0], [0.0, 0.1]]))
        U = S.Zonotope(np.array([0.0]), np.array([[0.1]]))
        Y = f.evaluate(Z, U)
        pts = Z.rand_point(20, rng=cora.Rng(4))
        self.assertTrue(Y.contains(f.evaluate(pts, u=np.array([0.05]))).all())
        Jx, Ju = f.jacobian(np.array([0.5, 2.0]), np.array([0.0]))
        np.testing.assert_allclose(Jx, [[2.0, 0.5], [math.cos(0.5), 0.0]])
        # lifted into states 2 and 0 of three, input 1 of two
        lifted = f.lift(3, 2, [2, 0], [1], True)
        np.testing.assert_allclose(lifted.evaluate(np.array([2.0, 7.0, 0.5]), u=np.array([0.0, 1.0])),
                                   [math.sin(0.5), 7.0, 2.0])
        sync = D.NonlinearReset.synchronize([f], [])
        res = sync.resolve([[cora.tensor.Expr.var(1)]], [[D.InputBind(-1, 0)]])
        self.assertEqual(res.input_dim, 1)

    def test_transitions(self):
        t = D.Transition(S.Interval(np.array([0.0]), np.array([1.0])), D.LinearReset(np.eye(1)), 1, "s")
        self.assertEqual(t.label, "s")
        self.assertFalse(t.is_instant)
        # the guard lifted to state 1, then two lifts synchronized
        L = t.lift(2, 0, [1], [], True)
        self.assertTrue(L.guard.contains(np.array([5.0, 0.5])))
        j = D.Transition.synchronize([t.lift(2, 0, [0], [], False), t.lift(2, 0, [1], [], False)], [], 3)
        self.assertEqual(j.target, 3)
        self.assertFalse(j.guard.contains(np.array([0.5, 2.0])))


class Parallel(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_instant_transitions_jump_together(self):
        # x_a := x_b and x_b := x_a without label and guard: both read the states before the jump
        full, still = S.Polytope.inf(1), D.LinearSys(np.zeros((1, 1)), np.zeros((1, 1)))
        other = D.LinearReset(np.zeros((1, 1)), np.ones((1, 1)), np.zeros(1))
        part = [D.HybridAutomaton(n, [D.Location("a", full, [D.Transition(full, other, 1)], still),
                                      D.Location("b", full, [], still)]) for n in ("A", "B")]
        P = D.ParallelHybridAutomaton("swap", part, [[D.InputBind(1, 0)], [D.InputBind(0, 0)]])
        R = P.reach(S.Zonotope(np.array([1.0, 2.0]), 0.1 * np.eye(2)), t_final=1.0, time_step=0.5,
                    start_locations=[0, 0], guard_intersect="zono_girard")
        self.assertEqual(len(R.branches), 2)
        end = R.branches[-1].time_point[-1].interval()
        np.testing.assert_allclose(end.inf, [1.9, 0.9])

    def test_product(self):
        P = thermostats()
        self.assertEqual((P.dim, P.input_dim, P.number_of_locations), (2, 1, 4))
        self.assertEqual(P.location_tuple(P.location_index([1, 0])), [1, 0])
        # the merged parts of the start tuple
        sys = P.merge_flows([0, 0])
        np.testing.assert_allclose(sys.A, [[-1.0, 0.0], [0.5, -1.0]])
        np.testing.assert_allclose(sys.c, [3.0, 4.0])
        self.assertTrue(P.merge_invariants([0, 0]).contains(np.array([1.0, 1.0])))
        self.assertEqual([t.target for t in P.merge_transition_sets([0, 0])], [1, 2])
        self.assertEqual(P.location_product([1, 1]).name, "off x off")

    def test_reach_holds_runs(self):
        P = thermostats()
        R0 = S.Zonotope(np.array([1.8, 2.8]), 0.05 * np.eye(2))
        U = S.Zonotope(np.array([0.2]), np.array([[0.05]]))
        R = P.reach(R0, t_final=1.0, time_step=0.01, start_locations=[0, 0], input_set=U)
        self.assertTrue(R.verified)
        # random runs, one run, and the random runs of a component
        traj = P.simulate_random(R0, 1.0, [0, 0], 5, cora.Rng(5), input_set=U, time_step=0.1)
        self.assertEqual(traj.x.shape[0], 5)
        run = P.simulate(np.array([1.8, 2.8]), 1.0, [0, 0], input=np.array([0.2]))
        self.assertEqual(run.x.shape[-1], 2)
        HA = P.components[0]
        one = HA.simulate_random(S.Zonotope(np.array([1.5]), np.array([[0.1]])), 0.5, 3, cora.Rng(6),
                                 input_set=U)
        self.assertEqual(one.x.shape[0], 3)

    def test_instant_transition(self):
        box = S.Polytope(S.Interval(np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
        flow = D.LinearSys(np.zeros((2, 2)), np.zeros((2, 1)))
        full = S.Polytope.inf(2)
        # two locations that jump to each other at once: a livelock
        jump = D.LinearReset(np.eye(2), c=np.array([0.0, 0.0]))
        H = D.HybridAutomaton("loop", [D.Location("a", box, [D.Transition(full, jump, 1)], flow),
                                       D.Location("b", box, [D.Transition(full, jump, 0)], flow)])
        P = D.ParallelHybridAutomaton("p", [H], [[D.InputBind(-1, 0)]])
        R = P.reach(S.Zonotope(np.zeros(2), 0.1 * np.eye(2)), t_final=1.0, time_step=0.1,
                    start_locations=[0])
        self.assertEqual(len(R.branches), 3)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
