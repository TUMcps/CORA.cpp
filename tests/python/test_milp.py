"""test_milp - milinprog, the mixed-integer encodings and the falsification that uses them.
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: specification/@stl/robustnessEncodingMILP.m
# CORA: hybridDynamics/@hybridAutomaton/dynamicsEncodingMILP.m
# CORA: hybridDynamics/@hybridAutomaton/falsify.m
# CORA: contDynamics/@linearSys/falsify.m
# PROPERTY: coracpp/global/milinprog

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import itertools
import unittest

import cora
import numpy as np


def ball():
    """The bouncing ball with gravity 8, which lands on the times 0.5 and 1.5 from height 1."""
    floor = cora.sets.Polytope(np.array([[-1.0, 0.0]]), np.array([0.0]))
    guard = cora.sets.Polytope(np.array([[0.0, 1.0]]), np.zeros(1), np.array([[1.0, 0.0]]),
                               np.zeros(1))
    # the velocity turns at the floor
    bounce = cora.dynamics.LinearReset(np.array([[1.0, 0.0], [0.0, -1.0]]))
    flow = cora.dynamics.LinearSys(np.array([[0.0, 1.0], [0.0, 0.0]]), np.zeros((2, 1)))
    fall = cora.dynamics.Location(
        "fall", floor, [cora.dynamics.Transition(guard, bounce, 0)], flow, np.array([0.0, -8.0]))
    return cora.dynamics.HybridAutomaton("ball", [fall])


class Milinprog(unittest.TestCase):
    def test_random_programs_against_enumeration(self):
        # binary programs small enough to list every point
        rng = np.random.default_rng(3)
        for _ in range(40):
            n = int(rng.integers(2, 7))
            f = rng.integers(-5, 6, n).astype(float)
            A = rng.integers(-4, 5, (3, n)).astype(float)
            b = rng.integers(-3, 8, 3).astype(float)
            r = cora.milinprog(f, list(range(n)), A, b, lb=np.zeros(n), ub=np.ones(n))
            points = [np.array(x, float) for x in itertools.product([0, 1], repeat=n)]
            values = [f @ x for x in points if np.all(A @ x <= b)]
            if not values:
                self.assertEqual(r.status, "infeasible")
                continue
            # the least value of the list, at a point that meets the rows
            self.assertEqual(r.status, "optimal")
            self.assertAlmostEqual(r.fval, min(values), 5)
            self.assertTrue(np.all(A @ np.array(r.x) <= b + 1e-6))

    def test_a_ready_program_and_limits(self):
        # the largest integer with 2 x <= 7
        p = cora.MiLinProg(np.array([-1.0]), [0], np.array([[2.0]]), np.array([7.0]),
                           lb=np.zeros(1))
        self.assertEqual(list(cora.milinprog(p).x), [3.0])
        # a limit of no node gives no answer, an index out of range is refused
        self.assertEqual(cora.milinprog(p, max_nodes=0).status, "no_answer")
        with self.assertRaises(cora.CORAError):
            cora.milinprog(np.array([1.0]), [1])


class Encodings(unittest.TestCase):
    def test_robustness_encoding(self):
        sp = cora.specification
        x1, x2 = sp.StlExpr.variables("x", 2)
        phi = (x1 < 1).until(x2 > 0, sp.StlInterval(0.0, 1.0)).globally(sp.StlInterval(0.0, 0.5))
        E = phi.robustness_encoding_milp(0.5, 100.0)
        rng = np.random.default_rng(1)
        p = E.program
        # with the states fixed to a trace, the variable equals its robustness
        for _ in range(5):
            x = rng.uniform(-3, 3, (len(E.t), 2))
            lb, ub = np.array(p.lb), np.array(p.ub)
            for k, row in enumerate(E.states):
                lb[row] = ub[row] = x[k]
            # the least and the largest value of the variable agree
            for sign in [1.0, -1.0]:
                f = np.zeros(p.n)
                f[E.robustness] = sign
                r = cora.milinprog(f, p.intcon, p.Aineq, p.bineq,
                                   p.Aeq, p.beq, lb, ub)
                self.assertEqual(r.status, "optimal")
                self.assertAlmostEqual(r.x[E.robustness], phi.robustness(x, E.t), 6)

    def test_dynamics_encoding(self):
        X0 = cora.sets.Interval(np.array([1.0, 0.0]), np.array([1.0, 0.0]))
        t = [0.25 * i for i in range(9)]
        E = ball().dynamics_encoding_milp(t, X0, state_bound=100.0)
        r = cora.milinprog(E.program)
        self.assertEqual(r.status, "optimal")
        heights = [r.x[row[0]] for row in E.states]
        np.testing.assert_allclose(heights, [1, 0.75, 0, 0.75, 1, 0.75, 0, 0.75, 1], atol=1e-5)
        self.assertEqual(len(E.locations), 9)


class Falsify(unittest.TestCase):
    def setUp(self):
        # CORA's example of linearSys falsify
        sys = cora.dynamics.LinearSys(np.array([[-0.7, -2.0], [2.0, -0.7]]), np.eye(2))
        X0 = cora.sets.Zonotope(np.array([10.0, 10.0]), 0.1 * np.eye(2))
        U = cora.sets.Zonotope(np.array([-0.5, -0.5]), np.array([[0.5, 0.5]]))
        self.sys, self.X0, self.U = sys, X0, U
        self.x = cora.specification.StlExpr.variables("x", 2)

    def falsify(self, phi, **options):
        spec = [cora.specification.Specification.logic(phi)]
        return self.sys.falsify(spec, self.X0, 1.0, input_set=self.U, n_const_inp=20,
                                **options)

    def test_temporal_logic(self):
        x1, x2 = self.x
        window = cora.specification.StlInterval
        # CORA's test 7 and 8: falsifiable and not falsifiable
        hit = (x2 > 11).globally(window(0.0, 0.2)).finally_(window(0.0, 0.8))
        miss = (x2 > 11).globally(window(0.0, 0.08)).finally_(window(0.0, 0.9))
        until = (x2 > 4).until(x1 < -6.2, window(0.5, 1.0))
        # some runs violate it at the 20 grid points alone: x1 falls below -6 before x2 below 3.9
        never = ~(x1 > -6).until(x2 < 3.9, window(0.5, 1.0))
        for algorithm in ["single_opt", "multi_opt"]:
            for phi, expected in [(hit, True), (until, True), (miss, False), (never, False)]:
                r = self.falsify(phi, algorithm=algorithm)
                self.assertEqual(r.falsified, expected, (algorithm, str(phi), r.robustness))

    def test_hybrid_mix_int(self):
        X0 = cora.sets.Interval(np.array([0.9, -0.5]), np.array([1.1, 0.5]))
        box = cora.sets.Interval(np.array([-1.0, 1.5]), np.array([0.5, 10.0]))
        spec = [cora.specification.Specification.unsafe_set(box)]
        U = cora.sets.Zonotope(np.zeros(1), np.zeros((0, 1)))
        # the ball is fast and upward only after a bounce
        r = ball().falsify(spec, X0, 1.0, input_set=U, dynamics="mix_int", max_time=120)
        self.assertTrue(r.falsified, r.robustness)
        with self.assertRaises(cora.CORAError):
            ball().falsify(spec, X0, 1.0, dynamics="other")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
