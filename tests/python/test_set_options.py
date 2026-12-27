"""test_set_options - the types of the support function, random points and converted sets in Python.
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Mark Wetzlinger, Matthias Althoff, Tobias Ladner
# CORA: contSet/@contSet/supportFunc.m
# CORA: contSet/@contSet/randPoint.m
# CORA: contSet/@contSet/representsa.m
# CORA: contSet/@conPolyZono/interval.m
# CORA: contSet/@conPolyZono/supportFunc_.m
# CORA: contSet/@polyZonotope/supportFunc_.m
# CORA: contSet/@ellipsoid/representsa_.m
# CORA: contSet/@levelSet/representsa_.m
# CORA: contSet/@zonotope/and_.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.sets import (
    Capsule,
    ConPolyZono,
    ConZonotope,
    Ellipsoid,
    Interval,
    Polygon,
    Polytope,
    PolyZonotope,
    ZonoBundle,
    Zonotope,
)


# the box [0, 2] x [-1, 1] in the classes that hold it
def boxes():
    """The box in every class."""
    box = Interval([0.0, -1.0], [2.0, 1.0])
    Z = Zonotope(box)
    return [box, Z, Polytope(box), ConZonotope(Z), ZonoBundle([Z, Z]), PolyZonotope(Z)]


class SetOptions(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_support_function_types(self):
        d = np.array([1.0, 2.0])
        for S in boxes():
            self.assertAlmostEqual(float(S.support_function(d)), 4.0)
            self.assertAlmostEqual(float(S.support_function(d, "lower")), -2.0)
            # both ends at once
            R = S.support_function_range(d)
            np.testing.assert_allclose([R.inf[0], R.sup[0]], [-2.0, 4.0])
        with self.assertRaisesRegex(ValueError, "support_function_range"):
            boxes()[0].support_function(d, "range")

    def test_support_vector(self):
        d = np.array([1.0, -2.0])
        for S in boxes()[:5]:
            best, least = S.support_vector(d), S.support_vector(d, "lower")
            self.assertAlmostEqual(float(best.value), 4.0)
            np.testing.assert_allclose(best.x, [2.0, -1.0], atol=1e-9)
            np.testing.assert_allclose(least.x, [0.0, 1.0], atol=1e-9)
        # the factors of the generators, for the zonotopes
        np.testing.assert_allclose(Zonotope([0.0], [[2.0]]).support_vector([1.0]).factors, [1.0])
        self.assertIsNone(boxes()[0].support_vector(d).factors)
        with self.assertRaisesRegex(Exception, "support_vector"):
            boxes()[5].support_vector(d)

    def test_rand_point_types(self):
        corners = {(0.0, -1.0), (0.0, 1.0), (2.0, -1.0), (2.0, 1.0)}
        rng = cora.Rng(2)
        for S in boxes():
            self.assertEqual({tuple(x) for x in S.rand_point("all")}, corners)
            self.assertEqual(S.rand_point(5, "extreme", rng=rng).shape, (5, 2))
            self.assertEqual(S.rand_point(3).shape, (3, 2))
        triangle = Polygon(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
        self.assertEqual(triangle.rand_point("all").shape, (3, 2))
        with self.assertRaisesRegex(Exception, "all"):
            Capsule([0.0, 0.0], [1.0, 0.0], 1.0).rand_point("all")
        with self.assertRaises(ValueError):
            triangle.rand_point("all", "standard")

    def test_representsa_as(self):
        # the set in the class asked for, or None
        box, Z = boxes()[:2]
        self.assertIsInstance(Z.representsa_as("interval"), Interval)
        self.assertIsInstance(box.representsa_as("polytope"), Polytope)
        self.assertIsNone(box.representsa_as("point"))
        # an ellipsoid answers too
        self.assertTrue(Ellipsoid(np.eye(2)).representsa("capsule"))
        self.assertIsInstance(Ellipsoid(np.eye(2)).representsa_as("conPolyZono"), ConPolyZono)

    def test_methods_of_polynomial_sets(self):
        # a1 = 0.5 for the set {5 + a1}, so the constraint fixes the point 5.5
        S = ConPolyZono([5.0], [[1.0]], [[1]], [[1.0]], [0.5], [[1]])
        np.testing.assert_allclose(S.interval().sup, [6.0])
        for method in ("conZonotope", "interval", "split"):
            np.testing.assert_allclose(S.interval(method).inf, [5.5])
            self.assertAlmostEqual(float(S.support_function([1.0], "lower", method)), 5.5)
            np.testing.assert_allclose(S.support_function_range([1.0], method).sup, [5.5])
        with self.assertRaisesRegex(Exception, "quadProg"):
            S.interval("quadProg")
        square = PolyZonotope([0.0], [[1.0]], None, [[2]])
        self.assertAlmostEqual(float(square.support_function([1.0], "upper", "split", splits=4)), 1.0)

    def test_intersection_of_zonotopes(self):
        # two diamonds share the points (0, 0), (1, 0) and (0.5, 0.5)
        G = np.array([[0.5, 0.5], [0.5, -0.5]])
        both = Zonotope([0.0, 0.0], G) & Zonotope([1.0, 0.0], G)
        for x in ([0.0, 0.0], [1.0, 0.0], [0.5, 0.5]):
            self.assertTrue(both.contains(np.array(x), tol=1e-7))

    def test_converted_pairs(self):
        # every pair of the box with itself in another class
        for A in boxes():
            for B in boxes():
                S = cora.sets.plus(A, B)
                # the support function of a polynomial zonotope is a bound
                value = float(S.support_function(np.array([1.0, 0.0])))
                self.assertGreater(value, 4.0 - 1e-6)
                if not isinstance(S, PolyZonotope):
                    self.assertAlmostEqual(value, 4.0, 6)
                self.assertEqual(cora.sets.cart_prod(A, B).dim, 4)
        # the method of the class
        P = PolyZonotope(boxes()[1])
        self.assertEqual(P.cart_prod(P).dim, 4)

    def test_reduce_by_name(self):
        Z = Zonotope([0.0, 0.0], [[1.0, 0.0], [3.0, 3.0], [0.0, 2.0]])
        report = Z.reduce_adaptive_report(0.0)
        self.assertEqual((report.reduced, report.error), ([0, 2], 0.0))
        self.assertEqual(report.zonotope.nr_generators, 3)
        self.assertEqual(Z.reduce("adaptive", 10.0).nr_generators, 2)
        self.assertLessEqual(ConZonotope(Z).reduce(1, "pca").generators.shape[1], 2)
        self.assertEqual(ZonoBundle([Z, Z]).reduce(1, "combastel").zonotopes[0].nr_generators, 2)

    def test_random_points(self):
        rng = cora.Rng(1)
        for S in [boxes()[k] for k in (1, 2, 3, 4)]:
            points = S.rand_point(5, "uniform:hitAndRun", rng)
            self.assertTrue(np.all(S.contains(points, tol=1e-8)))
        self.assertEqual(boxes()[0].rand_point_gaussian(4, 0.9, rng).shape, (4, 2))

    def test_smaller_outputs(self):
        Z = Zonotope([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        self.assertEqual(sorted(Z.facet_generators()), [[0], [1], [2]])
        self.assertTrue(Z.polytope("outer:volume").contains(Z, tol=1e-9))
        # the halves of the box around it
        lower, upper = Z.split_bundle([1.0, 0.0])
        self.assertAlmostEqual(float(lower.support_function(np.array([1.0, 0.0]))), 0.0)
        self.assertAlmostEqual(float(upper.support_function(np.array([-1.0, 0.0]))), 0.0)
        M = Interval.from_center_delta([[2.0, 0.0]], [[1.0, 0.0]])
        for S in boxes()[1:5]:
            image = S.linear_map(M)
            self.assertAlmostEqual(float(image.support_function(np.array([1.0]))), 6.0, 6)
        # the longest generator and the factors left
        P = PolyZonotope(Z)
        self.assertEqual(P.longest_gen_factor(), P.id[2])
        self.assertFalse(ConPolyZono(P).is_empty_by_contraction("all", 2, 1))
        self.assertEqual(Ellipsoid(np.eye(2)).zonotope("outer:norm", 5).nr_generators, 5)

    def test_first_violation_of_a_list(self):
        Spec = cora.specification.Specification
        specs = [Spec.safe_set(Interval([-5.0], [5.0])), Spec.safe_set(Interval([-1.0], [1.0]))]
        far = np.array([[0.0], [0.5], [3.0]])
        at = Spec.first_violation_of(specs, far)
        self.assertEqual((at.specification, at.step, at.trajectory), (1, 2, -1))
        self.assertIsNone(Spec.first_violation_of(specs, far[:2]))
        self.assertEqual(Spec.first_violation_of(specs, Interval([0.0], [2.0])).specification, 1)
        T = cora.dynamics.Trajectory(x=far, time_step=0.1)
        at = Spec.first_violation_of(specs, T)
        self.assertEqual((at.specification, at.step, at.trajectory, at.sample), (1, 2, 0, 0))
        self.assertTrue(specs[0].check(T))
        self.assertFalse(specs[1].check(T))
        # the point 3 is 2 beyond the bound 1
        self.assertAlmostEqual(Spec.robustness(specs, T), -2.0)

    def test_reach_within_an_error(self):
        sys = cora.dynamics.LinearSys(np.array([[-1.0]]))
        R = sys.reach(
            initial_set=Interval([1.0], [2.0]).zonotope(), t_final=1.0, alg="adaptive", error=0.01
        )
        self.assertEqual(len(R.time), len(R.time_interval) + 1)
        self.assertLess(R.time_point[-1].interval().sup[0], 2 * np.exp(-1) + 0.01)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
