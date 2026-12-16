"""test_level_set - the LevelSet class in Python: constraints, queries, contractor and operations.
"""

# Authors:       Claude Sonnet 5.5
# Written:       11-November-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Mark Wetzlinger
# CORA: contSet/@levelSet/levelSet.m
# CORA: contSet/@levelSet/dim.m
# CORA: contSet/@levelSet/empty.m
# CORA: contSet/@levelSet/Inf.m
# CORA: contSet/@levelSet/contains_.m
# CORA: contSet/@levelSet/isIntersecting_.m
# CORA: contSet/@levelSet/tightenDomain.m
# CORA: contSet/@levelSet/and_.m
# CORA: contSet/@levelSet/not.m
# CORA: contSet/@levelSet/lift_.m
# CORA: contSet/@levelSet/splitEquality.m
# CORA: contSet/@levelSet/display.m
# CORA: specification/syntaxTree.m
# CORA: specification/syntaxTree.m:backpropagation
# CORA: specification/syntaxTree.m:plus
# CORA: specification/syntaxTree.m:minus
# CORA: specification/syntaxTree.m:times
# CORA: specification/syntaxTree.m:power
# CORA: specification/syntaxTree.m:sqrt
# CORA: specification/syntaxTree.m:exp
# CORA: specification/syntaxTree.m:sin
# CORA: specification/syntaxTree.m:cos
# CORA: specification/syntaxTree.m:tan

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Constraints(unittest.TestCase):
    # the dimension, the values and the derivative
    def test_values(self):
        ls = cora.sets.LevelSet(circle(), 2, "==")
        self.assertEqual(ls.dim, 2)
        self.assertEqual(ls.num_equations, 1)
        self.assertEqual(ls.comp_ops, ["=="])
        points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        np.testing.assert_allclose(ls.fun_han(points), [[-1.0], [0.0], [3.0]])
        self.assertAlmostEqual(ls.gradient(0, 0).eval([3.0, 4.0]), 6.0)
        F = ls.fun_han(box([0, 0], [1, 1]))
        np.testing.assert_allclose([F.inf[0], F.sup[0]], [-1.0, 1.0])

    # the empty set and the whole space
    def test_empty_and_inf(self):
        pts = np.array([[0.0, 0.0]])
        np.testing.assert_allclose(cora.sets.LevelSet.empty(2).fun_han(pts), [[1.0]])
        np.testing.assert_allclose(cora.sets.LevelSet.inf(2).fun_han(pts), [[-1.0]])

    # a wrong comparison or a state beyond the dimension
    def test_errors(self):
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.LevelSet(circle(), 2, "!=")
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            cora.sets.LevelSet(cora.tensor.Expr.var(3), 2, "<=")


class Queries(unittest.TestCase):
    # points, intervals, and the interval enclosure of another set
    def test_contains_and_intersecting(self):
        disc = cora.sets.LevelSet(circle(), 2, "<=")
        self.assertTrue(np.all(disc.contains(np.array([0.5, 0.0]))))
        self.assertFalse(np.all(disc.contains(np.array([[2.0, 0.0]]))))
        self.assertTrue(np.all(disc.contains(box([-0.5, -0.5], [0.5, 0.5]))))
        self.assertFalse(np.all(disc.contains(box([0, 0], [1, 1]))))
        circ = cora.sets.LevelSet(circle(), 2, "==")
        self.assertTrue(np.all(circ.is_intersecting(box([0, 0], [2, 2]))))
        self.assertFalse(
            np.all(circ.is_intersecting(cora.sets.Zonotope(np.array([3.0, 3.0]), 0.5 * np.eye(2))))
        )


class Operations(unittest.TestCase):
    # the contractor cuts to the solutions and reports an empty interval as None
    def test_tighten_domain(self):
        line = cora.sets.LevelSet(cora.tensor.Expr.var(0) - 1.0, 1, "==")
        J = line.tighten_domain(box([0], [3]))
        np.testing.assert_allclose([J.inf[0], J.sup[0]], [1.0, 1.0])
        sq = cora.sets.LevelSet(cora.tensor.Expr.var(0) ** 2 - 4.0, 1, "==")
        self.assertIsNone(sq.tighten_domain(box([-1], [1])))
        with self.assertRaises(cora.errors.NotSupported):
            line.tighten_domain(box([0], [3]), "taylor")

    # the solution of f(x, y) = f(x0, y0) stays in the contracted interval
    def test_tighten_domain_keeps_the_solution(self):
        x, y = cora.tensor.Expr.var(0), cora.tensor.Expr.var(1)
        tensor = cora.tensor
        cases = {
            "plus": (x + y, -3.0, 3.0),
            "minus": (x - 2.0 * y, -3.0, 3.0),
            "times": (x * y, 0.3, 3.0),
            "power": (x**3 + y, -2.0, 2.0),
            "sqrt": (tensor.sqrt(x) + y, 0.2, 4.0),
            "exp": (tensor.exp(x) - y, -2.0, 2.0),
            "sin": (tensor.sin(x) + y, -3.0, 3.0),
            "cos": (tensor.cos(x) - y, -3.0, 3.0),
            "tan": (tensor.tan(x) + y, -1.2, 1.2),
        }
        rng = np.random.default_rng(19)
        for name, (f, lo, hi) in cases.items():
            for _ in range(10):
                # a random solution point and a random interval around it
                p = rng.uniform(lo, hi, 2)
                w = rng.uniform(0.0, 1.0, 4)
                ls = cora.sets.LevelSet(f - f.eval(list(p)), 2, "==")
                low = [max(lo, p[0] - w[0] - 0.1), p[1] - w[1] - 0.1]
                high = [min(hi, p[0] + w[2] + 0.1), p[1] + w[3] + 0.1]
                J = ls.tighten_domain(box(low, high))
                self.assertIsNotNone(J, name)
                inf, sup = np.asarray(J.inf).ravel(), np.asarray(J.sup).ravel()
                self.assertTrue(np.all(inf <= p + 1e-9) and np.all(p - 1e-9 <= sup), name)

    # x2 + x1^2 = 0 on [-1, 1] x [-2, 2] has x2 = -x1^2, in [-1, 0]; an empty contraction is None
    def test_intersect(self):
        x1, x2 = cora.tensor.Expr.var(0), cora.tensor.Expr.var(1)
        parabola = cora.sets.LevelSet(x2 + x1 * x1, 2, "==")
        R = parabola.intersect(cora.sets.PolyZonotope(box([-1, -2], [1, 2])))
        np.testing.assert_allclose(np.asarray(R.interval().inf).ravel(), [-1.0, -1.0], atol=1e-12)
        np.testing.assert_allclose(np.asarray(R.interval().sup).ravel(), [1.0, 0.0], atol=1e-12)
        self.assertIsNone(
            cora.sets.LevelSet(circle(), 2, "==").intersect(cora.sets.PolyZonotope(box([3, 3], [4, 4])))
        )

    # complement, split, lift and the missing operations
    def test_complement_split_lift(self):
        disc = cora.sets.LevelSet(circle(), 2, "<=")
        self.assertEqual(disc.complement().comp_ops, ["<"])
        eq, ineq = cora.sets.LevelSet(
            [cora.tensor.Expr.var(0), cora.tensor.Expr.var(0) * 2.0], 1, ["==", "<="]
        ).split_equality()
        self.assertEqual(eq.comp_ops, ["=="])
        self.assertEqual(ineq.comp_ops, ["<="])
        lifted = cora.sets.LevelSet(circle(), 2, "==").lift(3, [2, 0])
        self.assertEqual(lifted.dim, 3)
        np.testing.assert_allclose(lifted.fun_han(np.array([[0.6, 7.0, 0.8]])), [[0.0]], atol=1e-12)
        with self.assertRaises(cora.errors.Noops):
            disc.interval()
        self.assertTrue(disc.display().startswith("LevelSet (dimension "))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def circle(r=1.0):
    """The constraint x^2 + y^2 - r^2 of two states."""
    x, y = cora.tensor.Expr.var(0), cora.tensor.Expr.var(1)
    return x ** 2 + y ** 2 - r * r


def box(lo, hi):
    return cora.sets.Interval(np.array(lo, dtype=float), np.array(hi, dtype=float))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
