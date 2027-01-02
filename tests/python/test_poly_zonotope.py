"""test_poly_zonotope - the PolyZonotope class in Python: constructors, queries and set operations."""

# Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6, Claude Opus 5.6
# Written:       11-November-2026
# Last update:   01-January-2027
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Tobias Ladner
# CORA: contSet/@polyZonotope/polyZonotope.m
# CORA: contSet/@zonotope/polyZonotope.m
# CORA: contSet/@interval/polyZonotope.m
# CORA: contSet/@polyZonotope/origin.m
# CORA: contSet/@polyZonotope/dim.m
# CORA: contSet/@polyZonotope/center.m
# CORA: contSet/@polyZonotope/zonotope.m
# CORA: contSet/@polyZonotope/interval.m
# CORA: contSet/@polyZonotope/supportFunc_.m
# CORA: contSet/@polyZonotope/project.m
# CORA: contSet/@polyZonotope/display.m
# CORA: contSet/@polyZonotope/plus.m
# CORA: contSet/@polyZonotope/exactPlus.m
# CORA: contSet/@polyZonotope/mtimes.m
# CORA: contSet/@polyZonotope/cartProd_.m
# CORA: contSet/@polyZonotope/enclose.m
# CORA: contSet/@polyZonotope/reduce.m
# CORA: contSet/@polyZonotope/quadMap.m
# CORA: contSet/@polyZonotope/randPoint_.m
# CORA: contSet/@polyZonotope/compact_.m
# CORA: contSet/@polyZonotope/isIntersecting_.m
# CORA: contSet/@polyZonotope/splitDepFactor.m
# CORA: contSet/@polyZonotope/splitLongestGen.m
# CORA: contSet/@polyZonotope/cartProd_.m
# CORA: contSet/@polyZonotope/getSubset.m
# CORA: contSet/@polyZonotope/replaceId.m
# CORA: contSet/@polyZonotope/restoreId.m
# CORA: contSet/@polyZonotope/rmId.m
# CORA: contSet/@polyZonotope/onlyId.m
# CORA: contSet/@polyZonotope/noIndep.m
# CORA: contSet/@polyZonotope/isBounded.m
# CORA: contSet/@polyZonotope/isFullDim.m
# CORA: contSet/@polyZonotope/isequal.m
# CORA: contSet/@polyZonotope/empty.m
# CORA: contSet/@polyZonotope/sum.m
# CORA: contSet/@polyZonotope/stack.m
# CORA: contSet/@polyZonotope/resolve.m
# CORA: contSet/@polyZonotope/subs.m
# CORA: contSet/@polyZonotope/restructure.m
# CORA: contSet/@polyZonotope/private/priv_restructureZono.m
# CORA: contSet/@polyZonotope/private/priv_restructureReduce.m
# CORA: contSet/@polyZonotope/private/priv_restructureReduceFull.m
# CORA: contSet/@polyZonotope/private/priv_restructureReducePart.m
# CORA: contSet/@polyZonotope/private/priv_restructureReduceDI.m
# CORA: contSet/@polyZonotope/representsa_.m
# CORA: contSet/@polyZonotope/matMap.m
# CORA: contSet/@polyZonotope/polyMap.m
# CORA: contSet/@polyZonotope/cubMap.m
# CORA: contSet/@polyZonotope/linComb.m
# CORA: contSet/@polyZonotope/lift_.m
# CORA: contSet/@polyZonotope/partZonotope.m
# CORA: contSet/@polyZonotope/convHull_.m
# CORA: contSet/@polyZonotope/jacobian.m
# CORA: contSet/@polyZonotope/outerApprox.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Constructor(unittest.TestCase):
    # the forms of the constructor and what they hold
    def test_forms(self):
        P = known()
        self.assertEqual(P.dim, 2)
        self.assertEqual(P.class_name, "PolyZonotope")
        np.testing.assert_array_equal(P.c, [1, 0])
        self.assertEqual(P.G.shape, (2, 2))
        self.assertEqual(P.E.shape, (2, 2))
        self.assertEqual(list(P.id), [1, 2])
        # a zonotope and an interval convert with E = I
        Z = cora.sets.PolyZonotope(cora.sets.Zonotope(np.array([1.0, 2.0]), np.eye(2)))
        np.testing.assert_array_equal(Z.E, np.eye(2, dtype=int))
        box = cora.sets.PolyZonotope(cora.sets.Interval(np.array([0.0, 0.0]), np.array([2.0, 4.0])))
        np.testing.assert_allclose(box.c, [1, 2])
        # the origin: a point, no generators
        O = cora.sets.PolyZonotope.origin(3)
        np.testing.assert_array_equal(O.c, np.zeros(3))
        self.assertEqual((O.G.shape, O.GI.shape), ((0, 3), (0, 3)))

    # sets built independently have different factors: exact_plus and stack do not merge them
    def test_independent_ids(self):
        Z1 = cora.sets.Zonotope(np.array([0.0]), np.array([[1.0]]))
        Z2 = cora.sets.Zonotope(np.array([0.0]), np.array([[-1.0]]))
        P1, P2 = cora.sets.PolyZonotope(Z1), cora.sets.PolyZonotope(Z2)
        self.assertFalse(set(P1.id) & set(P2.id))
        S = P1.exact_plus(P2)
        box = S.interval()
        np.testing.assert_allclose([box.inf[0], box.sup[0]], [-2, 2])
        T = cora.sets.PolyZonotope.stack([P1, P2])
        self.assertEqual(len(set(T.id)), 2)
        # the same set, mapped, keeps its factors
        N = P1.linear_map(-np.eye(1))
        self.assertEqual(list(N.id), list(P1.id))
        np.testing.assert_allclose(P1.exact_plus(N).interval().sup, [0])
        # the constructor without identifiers draws new ones; the given ones stay
        A = cora.sets.PolyZonotope(np.zeros(1), np.array([[1.0]]), None, np.array([[1]]))
        B = cora.sets.PolyZonotope(np.zeros(1), np.array([[1.0]]), None, np.array([[1]]))
        self.assertFalse(set(A.id) & set(B.id))
        drawn = list(cora.sets.PolyZonotope.fresh_ids(2))
        self.assertEqual(drawn[1] - drawn[0], 1)

    # equal exponents add
    def test_merge(self):
        P = cora.sets.PolyZonotope(np.zeros(1), np.array([[1.0], [2.0]]), None, np.array([[1, 1]]), [1])
        self.assertEqual(P.G.shape, (1, 1))
        np.testing.assert_allclose(P.G, [[3.0]])

    # generators of another dimension than the center are refused
    def test_refusals(self):
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            cora.sets.PolyZonotope(np.zeros(1), np.zeros((1, 2)), None, np.array([[1]]), [1])


class Operations(unittest.TestCase):
    def test_queries(self):
        P = known()
        box = P.interval()
        np.testing.assert_allclose(box.inf, [0, -4])
        np.testing.assert_allclose(box.sup, [2, 4])
        self.assertEqual(P.zonotope().class_name, "Zonotope")
        self.assertGreaterEqual(P.support_function(np.array([1.0, 0.0])), 2.0 - 1e-12)
        self.assertEqual(P.project([1]).dim, 1)
        self.assertTrue(P.display().startswith("PolyZonotope (dimension 2"))

    # the sums and the maps keep or free the factors
    def test_sums_and_maps(self):
        P = known()
        Z = cora.sets.Zonotope(np.array([1.0, 1.0]), np.array([[1.0, 0.0]]))
        np.testing.assert_allclose(P.plus(Z).c, [2, 1])
        self.assertEqual(P.plus(P).dim, 2)
        zero = P.exact_plus(P.linear_map(-np.eye(2)))
        self.assertEqual(zero.G.shape[0], 0)
        mapped = P.linear_map(2 * np.eye(2))
        np.testing.assert_allclose(mapped.c, [2, 0])
        widened = P.linear_map(cora.sets.Interval.from_center_delta(np.eye(2), 0.1 * np.eye(2)))
        self.assertEqual(widened.GI.shape[0], 3)
        self.assertEqual(P.cart_prod(Z).dim, 4)
        self.assertEqual(P.enclose(P.linear_map(np.zeros((2, 2)))).dim, 2)

    # reduce to a box, and the quadratic map
    def test_reduce_and_quad_map(self):
        P = known()
        R = P.reduce(1)
        self.assertEqual(R.G.shape[0], 0)
        self.assertEqual(R.GI.shape[0], 2)
        # by a method of the zonotope reduction
        self.assertEqual(P.reduce("pca", 1).G.shape[0], 0)
        with self.assertRaises(cora.errors.NotSupported):
            P.reduce("approxdep_girard", 2)
        Q = P.quad_map([np.array([[0.0, 1.0], [0.0, 0.0]])])
        self.assertEqual(Q.dim, 1)
        self.assertEqual(P.compact().dim, 2)

    # c = 1, 2 a + 3 a^2 halved along a: 2.75 + 2.5 b + 0.75 b^2 and 0.75 - 0.5 b + 0.75 b^2
    def test_split(self):
        G, GI = np.array([[2.0], [3.0]]), np.zeros((0, 1))
        P = cora.sets.PolyZonotope(np.array([1.0]), G, GI, np.array([[1, 2]]), [1])
        P1, P2 = P.split_dep_factor(1)

        # the column order is CORA's hash order, so compare the terms by exponent
        def terms(Q):
            e, g = np.asarray(Q.E).ravel().tolist(), np.asarray(Q.G).ravel().tolist()
            return sorted(zip(e, g, strict=True))

        np.testing.assert_allclose(np.asarray(P1.c).ravel(), [2.75])
        self.assertEqual(terms(P1), [(1, 2.5), (2, 0.75)])
        np.testing.assert_allclose(np.asarray(P2.c).ravel(), [0.75])
        self.assertEqual(terms(P2), [(1, -0.5), (2, 0.75)])
        L1, L2 = P.split_longest_gen()
        np.testing.assert_allclose(np.asarray(L1.G), np.asarray(P1.G))
        with self.assertRaises(cora.errors.WrongValue):
            P.split_dep_factor(7)

    # sampled points lie in the zonotope, and a polytope far away is missed
    def test_points_and_polytope(self):
        P = known()
        rng = cora.Rng(1)
        points = P.rand_point(30, rng=rng)
        self.assertEqual(points.shape, (30, 2))
        self.assertTrue(np.all(P.zonotope().contains(points)))
        miss = cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([-1.0]))
        hit = cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([1.0]))
        self.assertFalse(np.all(P.is_intersecting(miss)))
        self.assertTrue(np.all(P.is_intersecting(hit)))


class Factors(unittest.TestCase):
    # the identifiers: renamed, added, removed, split into parts
    def test_identifiers(self):
        P = known()
        R = P.replace_id([2], [1])
        self.assertEqual(list(R.id), [1])
        np.testing.assert_array_equal(R.E, [[1, 2]])
        self.assertEqual(list(P.replace_id([10, 20]).id), [10, 20])
        self.assertEqual(list(P.restore_id([2, 9]).id), [1, 2, 9])
        self.assertEqual(list(P.rm_id([1]).id), [2])
        A, B = P.only_id([1])
        self.assertEqual(list(A.id), [1])
        self.assertEqual(A.G.shape[0], 1)
        self.assertEqual(B.GI.shape[0], 1)
        self.assertEqual(P.no_indep().GI.shape[0], 0)
        with self.assertRaises(cora.errors.WrongValue):
            P.replace_id([1], [3, 4])
        with self.assertRaises(cora.errors.WrongValue):
            P.only_id([1, 1])

    # a factor fixed to a value or to an interval
    def test_get_subset(self):
        P = known()
        S = P.get_subset([1], np.array([0.5]))
        # the generator on the factor alone becomes constant and joins the center
        np.testing.assert_allclose(S.c, [1.5, 0.5])
        T = P.get_subset([1], cora.sets.Interval(np.array([-1.0]), np.array([1.0])))
        self.assertTrue(T.isequal(P))
        U = P.get_subset([1], cora.sets.Interval(np.array([0.0]), np.array([1.0])))
        self.assertEqual(U.dim, 2)
        with self.assertRaises(cora.errors.WrongValue):
            P.get_subset([5], np.array([0.5]))

    # equality, boundedness, interior and the empty set
    def test_predicates(self):
        P = known()
        self.assertTrue(P.isequal(P))
        self.assertFalse(P.isequal(P.linear_map(2 * np.eye(2))))
        self.assertTrue(P.is_bounded())
        Z = cora.sets.Zonotope(np.array([1.0, 1.0]), np.array([[1.0, 0.0], [0.0, 1.0]]))
        self.assertTrue(cora.sets.PolyZonotope(Z).isequal(Z))
        # no proof from the dependent generators alone; independent ones of rank 2 give one
        self.assertFalse(cora.sets.PolyZonotope(Z).is_full_dim())
        self.assertTrue(P.plus(cora.sets.Zonotope(np.zeros(2), np.eye(2))).is_full_dim())
        self.assertFalse(P.no_indep().is_full_dim())
        with self.assertRaises(cora.errors.NotSupported):
            cora.sets.PolyZonotope.empty(2)


class Substitution(unittest.TestCase):
    # factors set to values, replaced by polynomials, and sets summed or stacked
    def test_resolve_and_subs(self):
        P = known()
        S = P.resolve(np.array([0.5]), [2])
        self.assertEqual(list(S.id), [1])
        in_ = cora.sets.PolyZonotope(
            np.array([0.5]), np.array([[2.0], [0.5]]), np.zeros((0, 1)), np.array([[1, 2]]), [7]
        )
        # the substitution
        T = P.subs(in_, [2])
        self.assertEqual(sorted(T.id), [1, 7])
        # a wrong number of values
        with self.assertRaises(cora.errors.WrongValue):
            P.resolve(np.array([0.5, 0.5, 0.5]))
        # of several values only the first may lie outside [-1, 1]
        with self.assertRaises(cora.errors.WrongValue):
            P.resolve(np.array([0.5, 1.5]))
        with self.assertRaises(cora.errors.WrongValue):
            P.get_subset([1, 2], np.array([0.5, -1.5]))
        self.assertEqual(len(list(P.get_subset([1, 2], np.array([1.5, 0.5])).id)), 0)

    def test_sum_and_stack(self):
        # the sum, the stack, the restructure and the type test
        P = known()
        S = P.sum([P])
        np.testing.assert_allclose(S.c, [2, 0])
        # the stacked dimension
        T = cora.sets.PolyZonotope.stack([P, P])
        self.assertEqual(T.dim, 4)
        self.assertEqual(P.restructure().dim, 2)
        self.assertTrue(P.representsa("polyZonotope"))
        self.assertFalse(P.representsa("emptySet"))


class Maps(unittest.TestCase):
    # the maps and combinations: dimensions and identifiers, the points are checked in C++
    def test_linear_combination_and_lift(self):
        P = known()
        # the factors side by side, t last
        S = P.linear_combination(P)
        self.assertEqual(S.dim, 2)
        self.assertEqual(len(set(S.id)), 5)
        self.assertFalse(set(S.id) & set(P.id))
        self.assertEqual(P.lift(2, [1, 0]).dim, 2)
        with self.assertRaises(cora.errors.WrongValue):
            P.lift(1, [1, 0])

    def test_matrix_polynomial_and_cubic_maps(self):
        P = cora.sets.PolyZonotope(np.array([1.0, 2.0, 3.0, 4.0]), np.eye(4)[:2], None, None, [1, 2])
        # the matrix product and the polynomial map
        self.assertEqual(P.matrix_map(P, 2, 2, 2).dim, 4)
        coeff, E = np.array([[1.0, 2.0]]), np.array([[1, 0], [1, 1], [0, 0], [0, 0]])
        self.assertEqual(P.polynomial_map(coeff, E).dim, 1)
        # the cubic map and the grouping
        Q = known()
        self.assertEqual(Q.cubic_map([[np.eye(2), np.eye(2)]]).dim, 1)
        self.assertEqual(Q.part_zonotope([1]).dim, 2)
        with self.assertRaises(cora.errors.WrongValue):
            Q.part_zonotope([9])

    def test_convex_hull_and_jacobian(self):
        P = known()
        self.assertEqual(P.convex_hull().dim, 2)
        self.assertEqual(P.convex_hull(P).dim, 2)
        # the derivatives along the factors
        D = P.jacobian()
        self.assertEqual(len(D), 2)
        self.assertEqual(len(P.jacobian([2])), 1)
        with self.assertRaises(cora.errors.WrongValue):
            P.jacobian([9])

    def test_outer_approx(self):
        P = known()
        # a large tolerance boxes every generator that depends on a factor outside id
        self.assertEqual(P.outer_approx(10.0, []).num_dependent, 0)
        self.assertEqual(P.outer_approx(10.0, [1, 2]).num_dependent, 2)
        self.assertEqual(P.outer_approx(0.0, []).num_dependent, 2)
        with self.assertRaises(cora.errors.WrongValue):
            P.outer_approx(-1.0, [])

    def test_quad_prog_and_compact_methods(self):
        # 1 + x^2 over x in [-1, 1]
        square = cora.sets.PolyZonotope(np.array([1.0]), np.array([[1.0]]), None, np.array([[2]]), [1])
        self.assertAlmostEqual(float(square.support_function([1.0], "upper", "quadProg")), 2.0)
        self.assertAlmostEqual(float(square.support_function([1.0], "lower", "quadProg")), 1.0)
        P = known()
        for method in ("all", "states", "exponentMatrix"):
            self.assertEqual(P.compact(method).dim, 2)


class Restructure(unittest.TestCase):
    # restructure by a method: every family encloses the sampled points and keeps its orders
    def test_families(self):
        P = known()
        x = P.rand_point(200, rng=cora.Rng(1))
        for family in ("zonotope", "reduce", "reduceFull", "reducePart", "reduceDI"):
            with self.subTest(family=family):
                R = P.restructure(family + "Girard", 1)
                self.assertTrue(np.all(R.zonotope().contains(x, "exact", 1e-8)))
                if family in ("zonotope", "reduce", "reduceDI"):
                    self.assertEqual(R.GI.shape[0], 0)
        self.assertLessEqual(P.restructure("reduceDIPca", 2, 1).num_dependent, 2)

    def test_errors(self):
        P = known()
        for args in (("foo", 2), ("reduce", 2), ("reduceGirard", 0.5), ("reduceFoo", 2)):
            with self.subTest(args=args), self.assertRaises(cora.errors.WrongValue):
                P.restructure(*args)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def known():
    """(1, 0) + a (1, 1) + a b (0, 2) + (0, 1) t on the factors a (id 1) and b (id 2)."""
    return cora.sets.PolyZonotope(
        np.array([1.0, 0.0]),
        np.array([[1.0, 1.0], [0.0, 2.0]]),
        np.array([[0.0, 1.0]]),
        np.array([[1, 1], [0, 1]]),
        [1, 2],
    )


# ===========================================  MAIN  =========================================== #


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------  END OF CODE  ---------------------------------------- #

# ----------------------------------------  END OF CODE  ----------------------------------------- #
