"""test_level_set_syntax_tree - CORA's syntaxTree operations as nodes of the level-set contractor in Python.
"""

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Mark Wetzlinger
# CORA: specification/syntaxTree.m
# CORA: specification/syntaxTree.m:backpropagation
# CORA: specification/syntaxTree.m:plus
# CORA: specification/syntaxTree.m:minus
# CORA: specification/syntaxTree.m:times
# CORA: specification/syntaxTree.m:mtimes
# CORA: specification/syntaxTree.m:power
# CORA: specification/syntaxTree.m:mpower
# CORA: specification/syntaxTree.m:sum
# CORA: specification/syntaxTree.m:prod
# CORA: specification/syntaxTree.m:uminus
# CORA: specification/syntaxTree.m:uplus
# CORA: specification/syntaxTree.m:sqrt
# CORA: specification/syntaxTree.m:exp
# CORA: specification/syntaxTree.m:log
# CORA: specification/syntaxTree.m:sin
# CORA: specification/syntaxTree.m:cos
# CORA: specification/syntaxTree.m:tan
# CORA: specification/syntaxTree.m:asin
# CORA: specification/syntaxTree.m:acos
# CORA: specification/syntaxTree.m:atan
# CORA: specification/syntaxTree.m:sinh
# CORA: specification/syntaxTree.m:cosh
# CORA: specification/syntaxTree.m:tanh
# CORA: specification/syntaxTree.m:asinh
# CORA: specification/syntaxTree.m:acosh
# CORA: specification/syntaxTree.m:atanh

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


T = cora.tensor
X, Y, Z = T.Expr.var(0), T.Expr.var(1), T.Expr.var(2)

# each operation of syntaxTree as an expression, with a point in its domain
CASES = {
    "plus": (X + Y + 2.0, [0.5, -1.0, 0.0]),
    "minus": (X - Y - 1.0, [0.5, -1.0, 0.0]),
    "times": (3.0 * X, [0.7, 0.0, 0.0]),
    "mtimes": (X * Y, [0.7, 1.5, 0.0]),
    "power": (X ** 2, [0.7, 0.0, 0.0]),
    "mpower": (X ** 3, [-0.7, 0.0, 0.0]),
    "sum": (X + Y + Z, [0.5, 1.0, -0.2]),
    "prod": (X * Y * Z, [0.5, 1.0, 1.2]),
    "uminus": (-X + Y, [0.5, 1.0, 0.0]),
    "uplus": (X, [0.5, 0.0, 0.0]),
    # the elementary functions
    "sqrt": (X ** 0.5, [1.5, 0.0, 0.0]),
    "exp": (T.exp(X), [0.5, 0.0, 0.0]),
    "log": (T.log(X), [1.5, 0.0, 0.0]),
    "sin": (T.sin(X), [0.5, 0.0, 0.0]),
    "cos": (T.cos(X), [0.5, 0.0, 0.0]),
    "tan": (T.tan(X), [0.5, 0.0, 0.0]),
    # the inverse and the hyperbolic functions
    "asin": (T.asin(X), [0.3, 0.0, 0.0]),
    "acos": (T.acos(X), [0.3, 0.0, 0.0]),
    "atan": (T.atan(X), [1.2, 0.0, 0.0]),
    "sinh": (T.sinh(X), [0.8, 0.0, 0.0]),
    "cosh": (T.cosh(X), [0.8, 0.0, 0.0]),
    "tanh": (T.tanh(X), [0.8, 0.0, 0.0]),
    "asinh": (T.asinh(X), [0.8, 0.0, 0.0]),
    "acosh": (T.acosh(X), [2.0, 0.0, 0.0]),
    "atanh": (T.atanh(X), [0.4, 0.0, 0.0]),
}


# the contractor over each node
class SyntaxTreeNodes(unittest.TestCase):
    def test_every_node_keeps_its_solution(self):
        # f(x) = f(x0) on a box around x0: the contracted box keeps x0 (backpropagation)
        for op, (f, x0) in CASES.items():
            with self.subTest(op=op):
                ls = cora.sets.LevelSet(f - f.eval(x0), 3, "==")
                lo, hi = np.array(x0) - 0.25, np.array(x0) + 0.25
                J = ls.tighten_domain(cora.sets.Interval(lo, hi))
                self.assertIsNotNone(J)
                # x0 is computed with rounding: within the tolerance
                self.assertTrue(J.contains(np.array(x0), tol=cora.default_tol()))

    def test_narrowing(self):
        # a monotone function narrows the box to its root
        f = T.asinh(X)
        J = cora.sets.LevelSet(f - f.eval([0.8, 0.0, 0.0]), 3, "==").tighten_domain(
            cora.sets.Interval(np.array([-2.0, 0.0, 0.0]), np.array([3.0, 1.0, 1.0])))
        self.assertLess(float(np.asarray(J.sup)[0] - np.asarray(J.inf)[0]), 1e-6)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
