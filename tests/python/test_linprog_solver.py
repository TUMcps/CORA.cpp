"""test_linprog_solver - linear programs in Python and a solver of one's own written in Python

A solver that looks for the best vertex of a planar program and gives the multipliers of its rows
serves linprog and the set operations; one that lies changes no answer. The C++ test is
tests/global/test_linprog_solver.cpp.
"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import itertools
import unittest

import cora
import numpy as np
from cora.sets import Polytope


# the triangle x, y >= 0, x + y <= 1
TRIANGLE = {"Aineq": np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 1.0]]),
            "bineq": np.array([0.0, 0.0, 1.0])}


class VertexSolver:
    """The best vertex of a bounded planar program with inequalities only."""

    def __init__(self):
        self.calls = 0

    def __call__(self, lp, costs):
        self.calls += 1
        return [self.solve(np.asarray(lp.Aineq), np.asarray(lp.bineq), np.asarray(f))
                for f in costs]

    def solve(self, A, b, f):
        best = None
        for rows in map(list, itertools.combinations(range(len(b)), 2)):
            if abs(np.linalg.det(A[rows])) < 1e-9:
                continue
            x = np.linalg.solve(A[rows], b[rows])
            if np.all(A @ x <= b + 1e-9) and (best is None or f @ x < f @ best[0]):
                # f + A' y = 0 on the two rows of the vertex
                y = np.zeros(len(b))
                y[rows] = np.linalg.solve(A[rows].T, -f)
                if np.all(y >= -1e-9):
                    best = x, y
        if best is None:
            return cora.LinProgResult("infeasible")
        return cora.LinProgResult("optimal", best[0], best[1])


class LinProgTest(unittest.TestCase):
    def test_a_program(self):
        r = cora.linprog([-1.0, -2.0], **TRIANGLE)
        self.assertEqual(r.status, "optimal")
        np.testing.assert_allclose(r.x, [0.0, 1.0], atol=1e-12)
        self.assertAlmostEqual(r.fval, -2.0)
        # checked: a proved bound, and x <= 0, x >= 1 proved empty
        self.assertLessEqual(cora.linprog([-1.0, -2.0], **TRIANGLE, check=True).lower, -2.0)
        self.assertTrue(cora.linprog([1.0], [[1.0], [-1.0]], [0.0, -1.0], check=True).empty)
        with self.assertRaisesRegex(ValueError, "column per entry"):
            cora.linprog([1.0], **TRIANGLE)


class OwnSolver(unittest.TestCase):
    def test_it_serves_linprog_and_the_sets(self):
        # one call of linprog is one call of the solver, a set operation needs some
        solve = VertexSolver()
        P = Polytope(TRIANGLE["Aineq"], TRIANGLE["bineq"])
        with cora.linprog_solver(solve):
            self.assertTrue(cora.linprog_checked())
            r = cora.linprog([-1.0, -2.0], **TRIANGLE)
            self.assertEqual((solve.calls, r.fval), (1, -2.0))
            self.assertAlmostEqual(r.lower, -2.0)
            self.assertAlmostEqual(float(P.support_function([1.0, 2.0])), 2.0)
        self.assertGreater(solve.calls, 1)
        self.assertFalse(cora.linprog_checked())

    def test_a_wrong_solver_changes_no_answer(self):
        # three answers that are wrong for the triangle
        lies = [cora.LinProgResult("infeasible"), cora.LinProgResult("unbounded"),
                cora.LinProgResult("optimal", [0.0, 0.0], [0.0, 0.0, 0.0])]
        for lie in lies:
            with cora.linprog_solver(lambda lp, costs, lie=lie: [lie] * len(costs)):
                r = cora.linprog([-1.0, -2.0], **TRIANGLE)
            self.assertEqual((r.status, r.empty), ("optimal", False))
            self.assertAlmostEqual(r.fval, -2.0)

    def test_for_the_thread_and_its_errors(self):
        # in force until it is set back
        solve = VertexSolver()
        self.addCleanup(cora.set_linprog_solver, None)
        cora.set_linprog_solver(solve)
        cora.linprog([-1.0, -2.0], **TRIANGLE)
        cora.set_linprog_solver(None)
        cora.linprog([-1.0, -2.0], **TRIANGLE)
        self.assertEqual(solve.calls, 1)
        # what goes wrong inside the solver, or with its answers, is said
        with cora.linprog_solver(lambda lp, costs: 1 / 0), self.assertRaises(ZeroDivisionError):
            cora.linprog([-1.0, -2.0], **TRIANGLE)
        with cora.linprog_solver(lambda lp, costs: []), \
                self.assertRaisesRegex(ValueError, "0 answers to 1"):
            cora.linprog([-1.0, -2.0], **TRIANGLE)
        with self.assertRaisesRegex(ValueError, "status"):
            cora.LinProgResult("solved")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
