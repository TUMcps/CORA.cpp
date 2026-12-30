"""test_stl_model_checking - STL on reachable sets in Python: propositions, sampled time, RTL, verdicts.
"""

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   30-December-2026
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Benedikt Seidl, Florian Lercher
# CORA: specification/@stl/combineAtomicPropositions.m
# CORA: specification/@stl/consistentTimeStep.m
# CORA: specification/@stl/convert2set.m
# CORA: specification/@stl/evalPredicates.m
# CORA: specification/@stl/evaluateSignal.m
# CORA: specification/@stl/generateRandom.m
# CORA: specification/@stl/in.m
# CORA: specification/@stl/masks.m
# CORA: specification/@stl/nonlinearOperator.m
# CORA: specification/@stl/modelCheckReachSet.m
# CORA: specification/@stl/polytope2stl.m
# CORA: specification/@stl/sampledTime.m
# CORA: specification/@stl/stl2rtl.m
# CORA: specification/@rtl/rtl.m
# CORA: specification/@rtl/and.m
# CORA: specification/@rtl/or.m
# CORA: specification/@rtl/next.m
# CORA: specification/@rtl/disp.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import math
import unittest

import cora
import numpy as np


sp = cora.specification
K = sp.Kleene


def halfspace(a, c):
    """The halfspace a x <= c as a polytope."""
    return cora.sets.Polytope(np.array([a], dtype=float), np.array([c], dtype=float))


# the dynamics and the propositions of the cases
def rotation(t_final):
    """CORA's rotation x' = (-x2, x1) from the point (0, -1), steps of 0.5."""
    sys = cora.dynamics.LinearSys(np.array([[0.0, -1.0], [1.0, 0.0]]))
    X0 = cora.sets.Zonotope(np.array([0.0, -1.0]), np.zeros((0, 2)))
    return sys.reach(X0, time_step=0.5, t_final=t_final, taylor_terms=10, zonotope_order=10)


def prop(name):
    """A proposition of the name over [0, 1]."""
    return sp.Stl.proposition(name, sp.AtomicProposition(cora.sets.Interval(np.zeros(1), np.ones(1))))


class Propositions(unittest.TestCase):
    def setUp(self):
        self.x = sp.StlExpr.variables("x", 2)

    def test_convert2set_and_back(self):
        # convert2set and back
        x = self.x
        P = ((x[0] < 1.0) & (x[1] >= 0.0)).convert2set()
        self.assertIsInstance(P, cora.sets.Polytope)
        self.assertTrue(P.contains(np.array([0.5, 0.5])))
        self.assertIsInstance((x[0] * x[0] < 1.0).convert2set(), cora.sets.LevelSet)
        phi = sp.Stl.polytope2stl(x, halfspace([1.0, 0.0], 2.0))
        self.assertEqual(str(phi), "x1 <= 2")
        box = cora.sets.Interval(np.array([0.0, 0.0]), np.array([1.0, 2.0]))
        self.assertEqual(len(sp.Stl.in_(x, box).get_clauses("cnf")), 4)
        with self.assertRaises(cora.errors.NotSupported):
            ((x[0] < 1.0) | (x[1] < 1.0)).convert2set()

    def test_combine_and_masks(self):
        # combine and masks
        x = self.x
        original = ((x[0] < 5.0) & (x[1] > 7.0)).finally_(sp.StlInterval(2, 3))
        phi, aps = original.combine_atomic_propositions()
        self.assertEqual(sorted(aps), ["x1 < 5", "x2 > 7"])
        self.assertEqual(str(phi), str(original))
        m = prop("x").finally_(sp.StlInterval(1.2, 1.4)).masks()
        np.testing.assert_allclose(m["x"].time, [1.2, 1.4])
        self.assertEqual(list(m["x"].value), [False, True])
        q = prop("q")
        self.assertEqual(q.name, "q")
        self.assertEqual(q.atomic_proposition.set.dim, 1)

    def test_evaluate_signal(self):
        # evaluate signal
        p, q = prop("P"), prop("Q")
        F, U, T = K.false_, K.unknown, K.true_
        sigs = {"P": sp.FiniteKleeneSignal([1.5, 2.5, 7.0, 8.5, 10], [F, U, T, U, F]),
                "Q": sp.FiniteKleeneSignal([2.0, 3.5, 4.5, 5.5, 6.5, 7.5, 9.0, 10], [F, U, T, U, T, F, U, F])}
        s = p.until(q, sp.StlInterval(0, 0.5)).evaluate_signal(9, sigs)
        np.testing.assert_allclose(s.time, [1.5, 3.0, 4.5, 5.0, 6.5, 7.0, 9])
        b = p.evaluate_signal(1, {"P": sp.FiniteSignal([2.0], [True])})
        self.assertTrue(b.at(0.5))


class SampledTime(unittest.TestCase):
    def setUp(self):
        x = sp.StlExpr.variables("x", 2)
        self.p, self.q = x[0] < 5.0, x[1] > 0.0

    def test_windows(self):
        # windows
        p = self.p
        w = sp.StlInterval(0.25, 1.3)
        self.assertTrue(p.finally_(w).consistent_time_step(0.5).isequal(p.finally_(sp.StlInterval(0.5, 1.0))))
        self.assertTrue(p.next(2).sampled_time(0.5).isequal(p.next(4)))
        g = p.globally(sp.StlInterval(0, 2)).assign_identifiers()[0]
        self.assertEqual(str(g.eval_predicates([[K.true_, K.true_]])), "true")
        self.assertEqual(str(g.sampled_time(1.0, time_int=[[K.true_, K.true_]])), "true")

    def test_rtl(self):
        # rtl
        p, q = self.p, self.q
        psi, clauses = (p | q.next(2)).stl2rtl(2)
        self.assertEqual(str(psi), "(X[0](A(x1 < 5)) | X[1](A(x2 > 0)))")
        self.assertEqual(len(clauses), 1)
        a = sp.Rtl(p)
        self.assertEqual(a.kind, sp.RtlKind.all)
        self.assertEqual(str(a.next(1.5) & sp.Rtl(q)), "(X[1.5](A(x1 < 5)) & A(x2 > 0))")
        self.assertEqual(str(a.or_(a)), "(A(x1 < 5) | A(x1 < 5))")
        self.assertEqual(a.next(0.5).time, 0.5)
        self.assertTrue(a.and_(a).lhs.formula.isequal(p))
        with self.assertRaises(cora.errors.WrongValue):
            a.next(0.3)


class ModelChecking(unittest.TestCase):
    def test_generate_random(self):
        # a seed gives one formula; the options bound the times and the nesting
        a = sp.Stl.generate_random(cora.Rng(3), dimension=2, nr_operators=4, final_time=2.0, time_step=0.5)
        b = sp.Stl.generate_random(cora.Rng(3), dimension=2, nr_operators=4, final_time=2.0, time_step=0.5)
        self.assertTrue(a.isequal(b))
        self.assertLessEqual(a.maximum_time(), 4 * 2.0)
        dom = cora.sets.Interval(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
        phi = sp.Stl.generate_random(cora.Rng(4), nr_operators=1, domain=dom)
        self.assertIsInstance(phi, sp.Stl)
        with self.assertRaises(cora.errors.WrongValue):
            sp.Stl.generate_random(cora.Rng(1), final_time=1.0, time_step=0.5)

    def test_apply(self):
        # sin(x1) < 0.5 as a node, at a state and as a set
        x = sp.StlExpr.variables("x", 2)
        e = x[0].apply("sin")
        self.assertEqual(str(e), "sin(x1)")
        self.assertFalse(e.is_linear())
        phi = e < 0.5
        self.assertTrue(phi.model_check_trace(np.array([[0.1, 0.0], [0.1, 0.0]]), [0.0, 1.0]))
        self.assertFalse(phi.model_check_trace(np.array([[1.5, 0.0], [1.5, 0.0]]), [0.0, 1.0]))
        self.assertIsInstance(phi.convert2set(), cora.sets.LevelSet)
        with self.assertRaises(cora.errors.WrongValue):
            x[0].apply("cot")

    def test_cora_cases(self):
        # cora cases
        y = sp.StlExpr.variables("y", 2)
        point = math.sqrt(2) / 2
        eq1 = (y[1] < -point).until(y[0] > point, sp.StlInterval(0, 2))
        eq2 = sp.Stl.in_(y, halfspace([0.0, -1.0], -0.4)).finally_(sp.StlInterval(1, 2))
        R2, R25 = rotation(2.0), rotation(2.5)
        for method in ("rtl", "signals", "incremental"):
            self.assertFalse(eq1.model_check_reach_set(R2, method))
            self.assertTrue(eq2.model_check_reach_set(R25, method))
        self.assertTrue(eq2.model_check_reach_set([R25]))
        with self.assertRaises(cora.errors.WrongValue):
            eq1.model_check_reach_set(R2, "exact")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
