"""test_cont_set_generic - the operations of every set (ContSet) on an interval, a zonotope, a set

written in Python: center, dim, is_bounded, is_full_dim, reduce, linear_map, enlarge, minus,
mink_diff, isequal, eq, ne, decompose, project_high_dim, project_on_hyperplane,
generate_random, lift, norm, enclose and the unchecked and_, contains_ and isIntersecting_ forms.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
# Written:       03-November-2026
# Last update:   27-December-2026
# Reviewed:      ---

# CORA authors: Tobias Ladner, Mark Wetzlinger, Niklas Kochdumper
# CORA: contSet/@contSet/center.m
# CORA: contSet/@contSet/dim.m
# CORA: contSet/@contSet/isBounded.m
# CORA: contSet/@contSet/isFullDim.m
# CORA: contSet/@contSet/reduce.m
# CORA: contSet/@contSet/mtimes.m
# CORA: contSet/@contSet/enlarge.m
# CORA: contSet/@contSet/minus.m
# CORA: contSet/@contSet/minkDiff.m
# CORA: contSet/@contSet/and.m
# CORA: contSet/@contSet/contains.m
# CORA: contSet/@contSet/isequal.m
# CORA: contSet/@contSet/eq.m
# CORA: contSet/@contSet/ne.m
# CORA: contSet/@contSet/decompose.m
# CORA: contSet/@contSet/projectHighDim.m
# CORA: contSet/@contSet/projectHighDim_.m
# CORA: contSet/@contSet/projectOnHyperplane.m
# CORA: contSet/@contSet/generateRandom.m
# CORA: contSet/@contSet/and_.m
# CORA: contSet/@contSet/contains_.m
# CORA: contSet/@contSet/isIntersecting.m
# CORA: contSet/@contSet/isIntersecting_.m
# CORA: contSet/@contSet/interval.m
# CORA: contSet/@contSet/supportFunc.m
# CORA: contSet/@contSet/supportFunc_.m
# CORA: contSet/@contSet/uminus.m
# CORA: contSet/@contSet/uplus.m
# CORA: contSet/@contSet/times.m
# CORA: contSet/@contSet/compact.m
# CORA: contSet/@contSet/compact_.m
# CORA: contSet/@contSet/cartProd_.m
# CORA: contSet/@contSet/convHull_.m
# CORA: contSet/@contSet/lift.m
# CORA: contSet/@contSet/lift_.m
# PROPERTY: contSet/@contSet/lift_.m
# CORA: contSet/@contSet/norm.m
# CORA: contSet/@contSet/norm_.m
# CORA: contSet/@contSet/enclose.m
# CORA: contSet/@contSet/cartProd.m
# CORA: contSet/@contSet/convHull.m
# CORA: contSet/@contSet/or.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Generic(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.I = box([-1.0, 0.0], [1.0, 2.0])
        self.Z = zonotope([1.0, 0.0], [[0.5, 0.0], [0.0, 0.5]])

    def test_center_dim_and_queries(self):
        self.assertEqual(cora.sets.ContSet.center.fget(self.I).tolist(), [0.0, 1.0])
        self.assertEqual((self.I.dim, self.Z.dim), (2, 2))
        self.assertTrue(cora.sets.ContSet.is_bounded(self.I) and cora.sets.ContSet.is_bounded(self.Z))
        self.assertFalse(cora.sets.Interval.unbounded(2).is_bounded())
        self.assertTrue(cora.sets.ContSet.is_full_dim(self.Z))
        self.assertFalse(cora.sets.ContSet.is_full_dim(zonotope([0.0, 0.0], [[1.0, 1.0]])))
        thin = box([0.0], [1e-4])
        self.assertTrue(thin.is_full_dim())
        self.assertFalse(thin.is_full_dim(tol=1e-3))
        with self.assertRaises(cora.errors.WrongValue):
            self.I.is_full_dim(tol=-1.0)

    def test_maps_and_shifts(self):
        M = np.array([[1.0, 1.0], [0.0, 1.0]])
        R = cora.sets.ContSet.linear_map(self.I, M)
        # generic linear maps and enlarge
        self.assertEqual((R.inf.tolist(), R.sup.tolist()), ([-1.0, 0.0], [3.0, 2.0]))
        self.assertEqual(
            cora.sets.ContSet.linear_map(self.Z, M).generators.tolist(), [[0.5, 0.0], [0.5, 0.5]]
        )
        E = cora.sets.ContSet.enlarge(self.Z, np.array([2.0, 3.0]))
        self.assertEqual(E.center.tolist(), [1.0, 0.0])
        self.assertEqual(E.generators.tolist(), [[1.0, 0.0], [0.0, 1.5]])
        self.assertEqual(cora.sets.ContSet.enlarge(self.I, 2.0).sup.tolist(), [2.0, 3.0])
        # minus and the Minkowski difference
        m = cora.sets.ContSet.minus(self.Z, np.array([1.0, 1.0]))
        self.assertEqual(m.center.tolist(), [0.0, -1.0])
        d = cora.sets.ContSet.mink_diff(self.I, box([-0.5, 0.0], [0.5, 0.5]))
        self.assertEqual((d.inf.tolist(), d.sup.tolist()), ([-0.5, 0.0], [0.5, 1.5]))
        with self.assertRaises(cora.errors.DimensionMismatch):
            cora.sets.ContSet.linear_map(self.I, np.ones((1, 3)))

    def test_reduce_decompose_and_embedding(self):
        Z = cora.sets.Zonotope.generate_random(cora.Rng(5), 2, nr_generators=7)
        R = cora.sets.ContSet.reduce(Z, 1)
        self.assertEqual(np.asarray(R.generators).shape[0], 2)
        self.assertEqual(cora.sets.ContSet.reduce(self.I, 3).sup.tolist(), self.I.sup.tolist())
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.ContSet.reduce(self.I, 0)
        I3 = box([-1.0, 0.0, 2.0], [1.0, 2.0, 5.0])
        # decompose into blocks
        parts = cora.sets.ContSet.decompose(I3, [[0, 1], [2, 2]])
        self.assertEqual([p.dim for p in parts], [2, 1])
        self.assertEqual(parts[1].inf.tolist(), [2.0])
        with self.assertRaises(cora.errors.WrongValue):
            I3.decompose([[1, 3]])
        H = cora.sets.ContSet.project_high_dim(self.Z, 4, [2, 0])
        self.assertEqual(H.center.tolist(), [0.0, 0.0, 1.0, 0.0])
        self.assertEqual(self.I.project_high_dim(4, [2, 0]).sup.tolist(), [2.0, 0.0, 1.0, 0.0])
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.ContSet.project_high_dim(self.Z, 1, [0, 0])

    def test_interval_hull_and_intersection(self):
        # the interval hull of a zonotope, and the generic intersection predicate of two sets
        H = cora.sets.ContSet.interval(self.Z)
        np.testing.assert_array_equal((H.inf, H.sup), ([0.5, -0.5], [1.5, 0.5]))
        self.assertTrue(cora.sets.is_intersecting(self.I, self.Z))
        self.assertFalse(cora.sets.is_intersecting(self.I, zonotope([5.0, 5.0], [[0.5, 0.0], [0.0, 0.5]])))
        with self.assertRaises(cora.errors.DimensionMismatch):
            cora.sets.is_intersecting(self.I, box([0.0], [1.0]))

    def test_project_on_hyperplane(self):
        Z = zonotope([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
        R = cora.sets.ContSet.project_on_hyperplane(Z, np.array([3.0, 3.0]), 6.0)
        self.assertAlmostEqual(R.support_function(np.array([1.0, 1.0])), 2.0)
        self.assertAlmostEqual(R.support_function(np.array([-1.0, -1.0])), -2.0)
        self.assertAlmostEqual(R.support_function(np.array([1.0, 0.0])), 2.0)
        self.assertAlmostEqual(R.support_function(np.array([-1.0, 0.0])), 0.0)
        with self.assertRaises(cora.errors.WrongValue):
            Z.project_on_hyperplane(np.zeros(2), 1.0)

    def test_equality(self):
        # equal sets of different classes
        Zi = zonotope([0.0, 1.0], [[1.0, 0.0], [0.0, 1.0]])
        self.assertTrue(cora.sets.isequal(Zi, self.I) and cora.sets.isequal(self.I, Zi))
        self.assertTrue(self.I == Zi and Zi == self.I and self.I != self.Z)
        self.assertNotEqual(self.I, box([-1.0, 0.0], [1.0, 2.001]))
        self.assertTrue(cora.sets.isequal(self.I, box([-1.0, 0.0], [1.0, 2.001]), tol=1e-2))
        self.assertFalse(self.I == 3)
        with self.assertRaises(cora.errors.DimensionMismatch):
            cora.sets.isequal(self.I, box([0.0], [1.0]))
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.isequal(self.I, self.I, tol=-1.0)

    def test_generate_random(self):
        rng = cora.Rng(3)
        S = cora.sets.generate_random(rng, 3, ["interval"])
        self.assertTrue(isinstance(S, cora.sets.Interval) and S.dim == 3)
        Z = cora.sets.generate_random(rng, 4, ["zonotope"])
        self.assertEqual(np.asarray(Z.generators).shape, (8, 4))
        classes = {type(cora.sets.generate_random(rng)) for _ in range(40)}
        self.assertEqual(classes, {cora.sets.Interval, cora.sets.Zonotope})
        with self.assertRaises(cora.errors.NotSupported):
            cora.sets.generate_random(rng, 2, ["polytope"])

    # intersections and pairs
    def test_unchecked_forms_and_pairs(self):
        J = box([0.5, 1.0], [3.0, 3.0])
        X = cora.sets.intersect(self.I, J)
        self.assertEqual((X.inf.tolist(), X.sup.tolist()), ([0.5, 1.0], [1.0, 2.0]))
        Z = zonotope([0.0, 1.0], [[0.5, 0.0], [0.0, 0.5]])
        self.assertTrue(np.all(cora.sets.contains(Z, box([-0.25, 0.75], [0.25, 1.25]))))
        self.assertFalse(np.all(cora.sets.contains(Z, J)))
        self.assertTrue(cora.sets.is_intersecting(self.I, J))
        self.assertIn(("isequal", "Zonotope", "Interval"), cora.sets.binary_pairs())

    def test_support_function(self):
        d = np.array([1.0, -1.0])
        self.assertEqual(cora.sets.ContSet.support_function(self.I, d), 1.0)
        self.assertEqual(cora.sets.ContSet.support_function(self.Z, d), 2.0)
        with self.assertRaises(cora.errors.DimensionMismatch):
            cora.sets.ContSet.support_function(self.I, np.ones(3))

    def test_uminus_uplus_and_times(self):
        N = cora.sets.ContSet.__neg__(self.Z)
        self.assertEqual(N.center.tolist(), [-1.0, 0.0])
        self.assertEqual(N.generators.tolist(), [[-0.5, 0.0], [0.0, -0.5]])
        self.assertEqual((-self.I).sup.tolist(), [1.0, 0.0])
        # unary plus and times
        P = +self.Z
        self.assertEqual(P.center.tolist(), self.Z.center.tolist())
        self.assertEqual(P.generators.tolist(), self.Z.generators.tolist())
        T = cora.sets.ContSet.times(self.Z, np.array([2.0, -1.0]))
        self.assertEqual(T.center.tolist(), [2.0, 0.0])
        self.assertEqual(T.generators.tolist(), [[1.0, 0.0], [0.0, -0.5]])
        self.assertEqual(cora.sets.ContSet.times(self.Z, 3.0).center.tolist(), [3.0, 0.0])
        for E in (cora.sets.EmptySet(2), cora.sets.Fullspace(2)):
            self.assertEqual(type(-E), type(E))
            self.assertEqual(type(+E), type(E))
            self.assertEqual(type(cora.sets.ContSet.times(E, np.array([1.0, 2.0]))), type(E))
        with self.assertRaises(cora.errors.DimensionMismatch):
            cora.sets.ContSet.times(self.I, np.ones(3))
        with self.assertRaises(cora.errors.Noops):
            -Custom()
        with cora.checks(False):
            self.assertEqual(cora.sets.ContSet.times(self.I, np.ones(2)).sup.tolist(), [1.0, 2.0])

    def test_compact(self):
        Z = zonotope([0.0, 0.0], [[1.0, 0.0], [0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
        self.assertEqual(np.asarray(cora.sets.ContSet.compact(Z).generators).shape, (3, 2))
        # compact by method
        self.assertEqual(np.asarray(cora.sets.ContSet.compact(Z, "all").generators).shape, (2, 2))
        self.assertEqual(np.asarray(cora.sets.ContSet.compact(Z, "aligned").generators).shape, (4, 2))
        self.assertEqual(np.asarray(cora.sets.ContSet.compact(Z, "zeros", 1.5).generators).shape, (1, 2))
        self.assertEqual(cora.sets.ContSet.compact(self.I, "anything", -1.0).sup.tolist(), [1.0, 2.0])
        self.assertIsInstance(cora.sets.ContSet.compact(cora.sets.EmptySet(2)), cora.sets.EmptySet)
        self.assertIsInstance(cora.sets.ContSet.compact(cora.sets.Fullspace(2)), cora.sets.Fullspace)
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.ContSet.compact(Z, "nonsense")
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.ContSet.compact(Z, "zeros", -1.0)
        with self.assertRaises(cora.errors.Noops):
            Custom().compact()

    # random intervals: the lifted one holds a point exactly if its entries at the positions lie in it
    def test_lift_random(self):
        rng = np.random.default_rng(7)
        for n, N in [(1, 2), (2, 4), (3, 3)]:
            lo, hi = -rng.random(n), rng.random(n)
            proj = [int(i) for i in rng.permutation(N)[:n]]
            L = box(lo.tolist(), hi.tolist()).lift(N, proj)
            for x in rng.uniform(-1.5, 1.5, (20, N)):
                inside = bool(np.all((x[proj] >= lo) & (x[proj] <= hi)))
                self.assertEqual(bool(np.all(L.contains(x))), inside)

    def test_lift(self):
        inf = float("inf")
        L = self.I.lift(4, [3, 1])
        self.assertEqual((L.inf.tolist(), L.sup.tolist()),
                         ([-inf, 0.0, -inf, -1.0], [inf, 2.0, inf, 1.0]))
        self.assertEqual(self.I.lift(3).inf.tolist(), [-1.0, 0.0, -inf])
        P = self.Z.lift(2, proj=[1, 0])
        self.assertEqual(P.center.tolist(), [0.0, 1.0])
        # lift keeps the center
        self.assertEqual(self.Z.lift(2).center.tolist(), self.Z.center.tolist())
        self.assertEqual(cora.sets.EmptySet(2).lift(4, [1, 3]).dim, 4)
        self.assertIsInstance(cora.sets.Fullspace(2).lift(4), cora.sets.Fullspace)
        for call in (lambda: self.I.lift(1), lambda: self.I.lift(3, [0]),
                     lambda: self.I.lift(3, [0, 3]), lambda: self.I.lift(3, [-1, 0])):
            with self.assertRaises(cora.errors.WrongValue):
                call()
        with self.assertRaises(cora.errors.NotDefined):
            self.Z.lift(3)
        with self.assertRaises(cora.errors.Noops):
            Custom().lift(3)
        with cora.checks(False):
            self.assertEqual(self.I.lift(3).dim, 3)

    def test_norm(self):
        self.assertAlmostEqual(self.I.norm(), 5.0 ** 0.5)
        self.assertEqual((self.I.norm(1), self.I.norm(float("inf")), self.I.norm("fro", "exact")),
                         (3.0, 2.0, 5.0 ** 0.5))
        self.assertAlmostEqual(self.Z.norm(), 2.5 ** 0.5)
        self.assertEqual((self.Z.norm(1), self.Z.norm(float("inf"))), (2.0, 1.5))
        self.assertAlmostEqual(self.Z.norm("fro"), 2.5 ** 0.5)
        # norms and invalid types
        self.assertEqual(cora.sets.EmptySet(2).norm(), -float("inf"))
        for call in (lambda: self.Z.norm(3), lambda: self.Z.norm("l2"),
                     lambda: self.Z.norm(2, "bogus")):
            with self.assertRaises(cora.errors.WrongValue):
                call()
        self.assertAlmostEqual(float(self.Z.norm(2, "ub_convex")), 2.5 ** 0.5, places=6)
        with self.assertRaises(cora.errors.Noops):
            cora.sets.Fullspace(2).norm()
        with self.assertRaises(cora.errors.Noops):
            Custom().norm()
        with cora.checks(False):
            self.assertEqual(self.Z.norm(1), 2.0)

    def test_enclose(self):
        J = box([2.0, -1.0], [3.0, 0.0])
        H = self.I.enclose(J)
        self.assertEqual((H.inf.tolist(), H.sup.tolist()), ([-1.0, -1.0], [3.0, 2.0]))
        Z2 = zonotope([0.0, 1.0], [[0.25, 0.0], [0.0, 0.25]])
        E = self.Z.enclose(Z2)
        # enclose bounds the support functions
        self.assertIsInstance(E, cora.sets.Zonotope)
        for d in ([1.0, 0.0], [0.0, -1.0], [1.0, 1.0]):
            d = np.array(d)
            self.assertGreaterEqual(E.support_function(d), self.Z.support_function(d) - 1e-12)
            self.assertGreaterEqual(E.support_function(d), Z2.support_function(d) - 1e-12)
        M = np.array([[1.0, 2.0], [0.0, 1.0]])
        A = self.Z.enclose(M, Z2)
        B = self.Z.enclose(self.Z.linear_map(M) + Z2)
        self.assertEqual(A.center.tolist(), B.center.tolist())
        self.assertEqual(np.asarray(A.generators).tolist(), np.asarray(B.generators).tolist())
        with self.assertRaises(cora.errors.DimensionMismatch):
            self.I.enclose(zonotope([0.0], [[1.0]]))
        for call in (lambda: self.I.enclose(self.Z), lambda: self.Z.enclose(self.I),
                     lambda: cora.sets.EmptySet(2).enclose(self.I), lambda: Custom().enclose(self.I)):
            with self.assertRaises(cora.errors.Noops):
                call()
        with cora.checks(False):
            self.assertIsInstance(self.I.enclose(J), cora.sets.Interval)

    def test_pairs_of_two_sets(self):
        # the product, the convex hull and the union of two boxes, computed by hand
        J = box([2.0], [3.0])
        P = cora.sets.cart_prod(self.I, J)
        self.assertEqual((P.inf.tolist(), P.sup.tolist()), ([-1.0, 0.0, 2.0], [1.0, 2.0, 3.0]))
        K = box([2.0, -1.0], [3.0, 0.0])
        for operation in (cora.sets.convex_hull, cora.sets.unite):
            H = operation(self.I, K)
            self.assertEqual((H.inf.tolist(), H.sup.tolist()), ([-1.0, -1.0], [3.0, 2.0]))
        with self.assertRaises(cora.errors.DimensionMismatch):
            cora.sets.convex_hull(self.I, J)

    def test_a_pair_without_an_entry_is_noops(self):
        for operation in (cora.sets.cart_prod, cora.sets.convex_hull):
            # a set without operation is refused
            with self.assertRaises(cora.errors.Noops):
                operation(self.Z, Custom())

    def test_a_python_set_has_no_operation(self):
        C = Custom()
        for call in (C.is_bounded, C.is_full_dim, lambda: C.reduce(1), lambda: C.enlarge(2.0)):
            with self.assertRaises(cora.errors.Noops):
                call()
        with self.assertRaises(cora.errors.Noops):
            _ = C == self.I
        with cora.checks(False):
            self.assertTrue(self.I.is_full_dim(tol=-1.0))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def box(lo, hi):
    return cora.sets.Interval(np.array(lo, dtype=float), np.array(hi, dtype=float))


def zonotope(c, G):
    return cora.sets.Zonotope(np.array(c, dtype=float), np.array(G, dtype=float))


class Custom(cora.sets.ContSet):
    """A set that implements only the layer the tests of the base class need."""

    def _dim(self):
        return 2

    def _center(self):
        return np.zeros(2)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
