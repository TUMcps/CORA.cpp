"""test_taylm - the Taylm class in Python: models, arithmetic, functions, accessors and bounds.

Models of intervals and zonotopes, the arithmetic, the elementary functions, quotients, the
accessors and the bounding methods.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
# Written:       11-November-2026
# Last update:   01-January-2027
# Reviewed:      ---

# CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
# CORA: contSet/@taylm/taylm.m
# CORA: contSet/@zonotope/taylm.m
# CORA: contSet/@taylm/dim.m
# CORA: contSet/@taylm/plus.m
# CORA: contSet/@taylm/minus.m
# CORA: contSet/@taylm/uminus.m
# CORA: contSet/@taylm/uplus.m
# CORA: contSet/@taylm/times.m
# CORA: contSet/@taylm/mtimes.m
# CORA: contSet/@taylm/power.m
# CORA: contSet/@taylm/mpower.m
# CORA: contSet/@taylm/private/priv_compress.m
# CORA: contSet/@taylm/private/priv_mergeProperties.m
# CORA: contSet/@taylm/private/priv_inverse.m
# CORA: contSet/@taylm/private/priv_minverse.m
# CORA: contSet/@taylm/interval.m
# CORA: contSet/@taylm/sin.m
# CORA: contSet/@taylm/cos.m
# CORA: contSet/@taylm/tan.m
# CORA: contSet/@taylm/exp.m
# CORA: contSet/@taylm/log.m
# CORA: contSet/@taylm/sqrt.m
# CORA: contSet/@taylm/asin.m
# CORA: contSet/@taylm/acos.m
# CORA: contSet/@taylm/atan.m
# CORA: contSet/@taylm/sinh.m
# CORA: contSet/@taylm/cosh.m
# CORA: contSet/@taylm/tanh.m
# CORA: contSet/@taylm/rdivide.m
# CORA: contSet/@taylm/mrdivide.m
# CORA: contSet/@taylm/prod.m
# CORA: contSet/@taylm/sum.m
# CORA: contSet/@taylm/det.m
# CORA: contSet/@taylm/trace.m
# CORA: contSet/@taylm/getCoef.m
# CORA: contSet/@taylm/getRem.m
# CORA: contSet/@taylm/getSyms.m
# CORA: contSet/@taylm/reexpand.m
# CORA: contSet/@taylm/optBnb.m
# CORA: contSet/@taylm/optBnbAdv.m
# CORA: contSet/@taylm/optLinQuad.m
# CORA: contSet/@taylm/optBernstein.m
# CORA: contSet/@affine/affine.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Models(unittest.TestCase):
    # an interval gives its own bounds, a zonotope its coordinates
    def test_factories(self):
        x = models()
        self.assertEqual(x[0].num_vars, 2)
        self.assertEqual(x[0].bounds(), (1.0, 3.0))
        z = cora.sets.Taylm.from_zonotope(
            cora.sets.Zonotope(np.array([1.0, 0.0]), np.array([[1.0, 1.0], [0.0, 2.0]]))
        )
        self.assertEqual(z[1].bounds(), (-3.0, 3.0))
        self.assertEqual(cora.sets.Taylm.constant(2.5, 3).bounds(), (2.5, 2.5))
        self.assertEqual(cora.sets.Taylm.from_range(-1.0, 3.0, 1).bounds(), (-1.0, 3.0))

    # sums keep the dependency, products and powers enclose
    def test_arithmetic(self):
        x = models()
        self.assertEqual((x[0] - x[0]).bounds(), (0.0, 0.0))
        self.assertEqual((x[0] + x[1]).bounds(), (1.0, 5.0))
        self.assertEqual(x[0].plus(1.0).bounds(), (2.0, 4.0))
        self.assertEqual((-x[0]).bounds(), (-3.0, -1.0))
        sq = x[0] * x[0]
        self.assertGreaterEqual(sq.bounds()[1], 9.0 - 1e-12)
        self.assertLessEqual(sq.bounds()[0], 1.0 + 1e-12)
        self.assertEqual((x[0] ** 0).bounds(), (1.0, 1.0))
        self.assertEqual(x[0].interval().inf[0], 1.0)
        # negative and half-integer powers, and the quotient of matrices
        four = cora.sets.Taylm.constant(4.0, 2)
        self.assertEqual((four ** -1).bounds(), (0.25, 0.25))
        self.assertEqual(four.power(1.5).bounds(), (8.0, 8.0))
        one, zero = cora.sets.Taylm.constant(1.0, 2), cora.sets.Taylm.constant(0.0, 2)
        q = cora.sets.Taylm.mrdivide([[four, one]], [[one * 2.0, zero], [zero, four]])
        self.assertAlmostEqual(q[0][0].bounds()[0], 2.0)
        self.assertAlmostEqual(q[0][1].bounds()[1], 0.25)

    # an expression on models, and the errors
    def test_evaluate_and_errors(self):
        x, y = cora.tensor.Expr.var(0), cora.tensor.Expr.var(1)
        g = cora.sets.Taylm.evaluate((x - 1.0) ** 2 + y ** 2, models())
        self.assertGreaterEqual(g.bounds()[1], 8.0 - 1e-12)
        with self.assertRaises(cora.errors.NotSupported):
            models()[0].power(0.25)
        with self.assertRaises(cora.errors.DimensionMismatch):
            models()[0].plus(cora.sets.Taylm.constant(1.0, 5))


class Functions(unittest.TestCase):
    # every elementary function encloses its values at random points of the variable
    def test_elementary_functions(self):
        rng = np.random.default_rng(4)
        x = cora.sets.Taylm.from_interval(cora.sets.Interval(np.array([0.2]), np.array([0.6])))[0]
        names = ("sin", "cos", "tan", "exp", "log", "sqrt", "asin", "acos", "atan", "sinh", "cosh", "tanh")
        numpy = {"asin": "arcsin", "acos": "arccos", "atan": "arctan"}
        for name in names:
            f = getattr(x, name)()
            lo, hi = f.remainder
            for a in rng.uniform(-1.0, 1.0, 20):
                y = getattr(np, numpy.get(name, name))(0.4 + 0.2 * a)
                p = float(f.get_syms().eval([a]))
                self.assertTrue(p + lo - 1e-9 <= y <= p + hi + 1e-9, name)
        with self.assertRaises(cora.errors.OutOfDomain):
            cora.sets.Taylm.from_interval(cora.sets.Interval(np.array([-1.0]), np.array([1.0])))[0].log()

    # quotients, sums, products, determinants and traces of lists and matrices of models
    def test_arithmetic_of_lists(self):
        x = models()
        q = x[0] / x[0]
        self.assertLessEqual(q.bounds()[0], 1.0)
        self.assertGreaterEqual(q.bounds()[1], 1.0)
        self.assertEqual((x[0] / 2.0).bounds(), (0.5, 1.5))
        self.assertEqual(x[0].rdivide(2.0).bounds(), (0.5, 1.5))
        self.assertLessEqual((1.0 / x[0]).bounds()[0], 1.0 / 3.0)
        self.assertEqual(cora.sets.Taylm.rdivide_of(1.0, x[0]).get_coef(), (1.0 / x[0]).get_coef())
        self.assertEqual(cora.sets.Taylm.sum([x[0], x[1]]).bounds(), (1.0, 5.0))
        self.assertEqual(cora.sets.Taylm.prod([x[0], x[0]]).get_coef(), (x[0] * x[0]).get_coef())
        self.assertEqual(cora.sets.Taylm.trace([[x[0], x[1]], [x[1], x[1]]]).bounds(), (1.0, 5.0))
        d = cora.sets.Taylm.det([[x[0], x[1]], [x[1], x[0]]])
        self.assertEqual(d.get_coef(), (x[0] * x[0] - x[1] * x[1]).get_coef())

    # the accessors, the re-expansion and the bounding methods
    def test_accessors_and_bounds(self):
        x = models()
        self.assertEqual(x[0].get_coef(), {(0, 0): 2.0, (1, 0): 1.0})
        self.assertEqual(cora.sets.Taylm.from_range(-1.0, 3.0, 1).remainder, (-2.0, 2.0))
        self.assertEqual(float(x[0].get_syms().eval([0.5, 0.0])), 2.5)
        half = x[0].reexpand(cora.sets.Interval(np.array([0.0, -1.0]), np.array([1.0, 1.0])))
        self.assertEqual(half.bounds(), (2.0, 3.0))
        a = cora.sets.Taylm.from_interval(cora.sets.Interval(np.array([-1.0]), np.array([1.0])))[0]
        f = a - a * a
        for method in ("int", "bnb", "bnbAdv", "linQuad", "bernstein"):
            interval = f.interval(method=method, eps=1e-3)
            self.assertLessEqual(float(interval.inf[0]), -2.0 + 1e-9)
            self.assertGreaterEqual(float(interval.sup[0]), 0.25)
        self.assertLess(float(f.interval("bnbAdv").sup[0]), 0.26)
        with self.assertRaises(cora.errors.WrongValue):
            f.interval("box")

    # affine arithmetic: the models of order 1
    def test_affine(self):
        y = cora.sets.Taylm.affine(cora.sets.Interval(np.array([-1.0]), np.array([1.0])))
        self.assertEqual(y[0].max_order, 1)
        self.assertEqual((y[0] * y[0]).remainder, (0.0, 1.0))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def models():
    """The models of the interval [1, 3] x [0, 2]."""
    return cora.sets.Taylm.from_interval(cora.sets.Interval(np.array([1.0, 0.0]), np.array([3.0, 2.0])))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
