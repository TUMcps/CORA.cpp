"""test_con_poly_zono - the ConPolyZono and PolyLevelSet classes in Python: the bindings."""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.6
# Written:       25-November-2026
# Last update:   01-January-2027
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contSet/@conPolyZono/conPolyZono.m
# CORA: contSet/@conPolyZono/origin.m
# CORA: contSet/@conPolyZono/empty.m
# CORA: contSet/@conPolyZono/dim.m
# CORA: contSet/@conPolyZono/center.m
# CORA: contSet/@conPolyZono/mtimes.m
# CORA: contSet/@conPolyZono/plus.m
# CORA: contSet/@conPolyZono/exactPlus.m
# CORA: contSet/@conPolyZono/cartProd_.m
# CORA: contSet/@conPolyZono/and_.m
# CORA: contSet/@conPolyZono/linComb.m
# CORA: contSet/@conPolyZono/convHull_.m
# CORA: contSet/@conPolyZono/project.m
# CORA: contSet/@conPolyZono/lift_.m
# CORA: contSet/@conPolyZono/compact_.m
# CORA: contSet/@conPolyZono/reduce.m
# CORA: contSet/@conPolyZono/split.m
# CORA: contSet/@conPolyZono/getSubset.m
# CORA: contSet/@conPolyZono/splitDepFactor.m
# CORA: contSet/@conPolyZono/splitLongestGen.m
# CORA: contSet/@conPolyZono/interval.m
# CORA: contSet/@conPolyZono/zonotope.m
# CORA: contSet/@conPolyZono/polyZonotope.m
# CORA: contSet/@conPolyZono/supportFunc_.m
# CORA: contSet/@conPolyZono/isequal.m
# CORA: contSet/@conPolyZono/representsa_.m
# CORA: contSet/@conPolyZono/display.m
# CORA: contSet/@conPolyZono/vertices_.m
# CORA: contSet/@zonotope/conPolyZono.m
# CORA: contSet/@conZonotope/conPolyZono.m
# CORA: contSet/@interval/conPolyZono.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Bindings(unittest.TestCase):
    # the constructor, the fields and the conversions
    def test_fields(self):
        S = known()
        self.assertEqual(S.dim, 2)
        self.assertEqual(S.class_name, "ConPolyZono")
        np.testing.assert_array_equal(S.c, [1, 0])
        self.assertEqual(S.E.shape, (2, 2))
        self.assertEqual(S.EC.shape, (2, 2))
        self.assertEqual(len(set(S.id)), 2)
        self.assertTrue(S.constraints.contains(np.array([[0.5, -0.4]]), tol=1e-12))
        self.assertIsInstance(S.poly_zonotope(), cora.sets.PolyZonotope)
        self.assertIsInstance(S.zonotope(), cora.sets.Zonotope)
        # the constraint cuts the factor domain: the default 'linearize' against 'drop' and 'none'
        self.assertEqual(S.zonotope("drop").nr_generators, 3)
        self.assertEqual(S.zonotope("none").nr_generators, 3)
        self.assertEqual(S.zonotope("forwardBackward").nr_generators, 6)
        np.testing.assert_allclose(S.zonotope().center, S.zonotope("linearize").center)
        with self.assertRaises(cora.errors.WrongValue):
            S.zonotope("fixpoint")
        Z = cora.sets.Zonotope(np.array([1.0, 2.0]), np.eye(2))
        self.assertEqual(cora.sets.ConPolyZono(Z).G.shape, (2, 2))
        self.assertEqual(cora.sets.ConPolyZono.origin(2).dim, 2)
        self.assertTrue(cora.sets.ConPolyZono.empty(2).representsa("emptySet"))
        self.assertTrue(cora.sets.ConPolyZono.origin(2).representsa("point"))
        self.assertTrue(S.display().startswith("ConPolyZono (dimension "))

    # the conversions of a zonotope, a constrained zonotope and an interval: members and constructor
    def test_members_of_the_other_sets(self):
        # a zonotope: the identity exponents, no constraint
        Z = cora.sets.Zonotope(np.array([1.0, 2.0]), np.array([[1.0, 0.0], [0.5, 2.0]]))
        S = Z.con_poly_zono()
        np.testing.assert_array_equal(S.c, [1.0, 2.0])
        np.testing.assert_array_equal(S.G, [[1.0, 0.0], [0.5, 2.0]])
        np.testing.assert_array_equal(S.E, np.eye(2))
        self.assertEqual(len(set(S.id)), 2)
        self.assertEqual(S.A.shape[0], 0)
        self.assertTrue(cora.sets.ConPolyZono(Z).isequal(S))
        # a constrained zonotope: its row on the identity monomials
        cz = cora.sets.ConZonotope(np.zeros(2), np.eye(2), np.array([[1.0, -1.0]]), np.array([0.5]))
        C = cz.con_poly_zono()
        np.testing.assert_array_equal(C.A, [[1.0, -1.0]])
        np.testing.assert_array_equal(C.b, [0.5])
        np.testing.assert_array_equal(C.EC, np.eye(2))
        self.assertTrue(cora.sets.ConPolyZono(cz).isequal(C))
        # an interval: a generator per side, also one of radius 0
        I = cora.sets.Interval(np.array([0.0, 1.0]), np.array([2.0, 1.0]))
        B = I.con_poly_zono()
        np.testing.assert_array_equal(B.c, [1.0, 1.0])
        np.testing.assert_array_equal(B.G, [[1.0, 0.0], [0.0, 0.0]])
        self.assertTrue(cora.sets.ConPolyZono(I).isequal(B))
        with self.assertRaises(cora.errors.NotSupported):
            cora.sets.Interval.empty(2).con_poly_zono()

    # the operations: each returns a set of the class
    def test_operations(self):
        S = known()
        M = np.array([[2.0, 1.0], [-1.0, 0.5]])
        for R in (
            S.linear_map(M),
            S.plus(S),
            S.plus(np.array([1.0, 2.0])),
            S.exact_plus(S),
            S.intersect(S),
            S.linear_combination(S),
            S.convex_hull(S),
            S.compact(),
            S.reduce(1),
            S.lift(2, [1, 0]),
            S.get_subset(1, box(0.25, 0.75)),
        ):
            self.assertIsInstance(R, cora.sets.ConPolyZono)
        # the operations that change the dimension or split
        self.assertEqual(S.cart_prod(S).dim, 4)
        self.assertEqual(S.project([1]).dim, 1)
        for halves in (S.split(0), S.split_dep_factor(1), S.split_longest_gen()):
            self.assertEqual(len(halves), 2)
        self.assertTrue(S.isequal(S))
        self.assertFalse(S.representsa("point"))
        I = S.interval()
        self.assertTrue(np.all(I.inf <= S.c) and np.all(S.c <= I.sup))
        # the zonotope's bound in the direction e1 reaches the interval's upper end
        bound = float(np.asarray(S.support_function(np.array([1.0, 0.0]))))
        self.assertGreaterEqual(bound, float(I.sup[0]) - 1e-9)
        self.assertGreater(np.asarray(S.vertices()).shape[0], 0)

    # "quadProg" on x = 5 + b1 with b1 = b2: the range is [4, 6]
    def test_support_function_quad_prog(self):
        S = cora.sets.ConPolyZono(
            np.array([5.0]),
            np.array([[1.0], [0.0]]),
            np.eye(2, dtype=int),
            np.array([[1.0, -1.0]]),
            np.array([0.0]),
            np.eye(2, dtype=int),
        )
        up = float(np.asarray(S.support_function(np.array([1.0]), "upper", "quadProg")))
        low = float(np.asarray(S.support_function(np.array([1.0]), "lower", "quadProg")))
        self.assertTrue(6.0 - 1e-6 <= up <= 6.0 + 1e-3)
        self.assertTrue(4.0 - 1e-3 <= low <= 4.0 + 1e-6)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def known():
    """(1, 0) + a1 (1, 0.5) + a1 a2^2 (0, 1) + b (0.25, 0) with a1 - 0.5 a2 = 0.7."""
    return cora.sets.ConPolyZono(
        np.array([1.0, 0.0]),
        np.array([[1.0, 0.5], [0.0, 1.0]]),
        np.array([[1, 1], [0, 2]]),
        np.array([[1.0, -0.5]]),
        np.array([0.7]),
        np.array([[1, 0], [0, 1]]),
        np.array([[0.25, 0.0]]),
        [1, 2],
    )


def box(lo, hi):
    """The interval [lo, hi] of one dimension."""
    return cora.sets.Interval(np.array([lo]), np.array([hi]))


# ===========================================  MAIN  =========================================== #


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------  END OF CODE  ----------------------------------------- #
