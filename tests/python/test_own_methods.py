"""test_own_methods - a method written in Python for the operations that choose one by name"""

# Authors:       Claude Sonnet 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: CORA chooses its methods by fixed strings.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np

from cora.sets import Polytope, Zonotope


def zonotope(c, G=()):
    """The zonotope with center c and the generators as rows of G."""
    c = np.asarray(c, dtype=float)
    return Zonotope(c, np.asarray(G, dtype=float).reshape(-1, c.size))


class TestOwnReductions(unittest.TestCase):
    def test_under_approximation(self):
        Z = zonotope([0, 0], [[1, 0], [0, 1], [0.5, 0.5]])
        cora.register(Zonotope.reduce_under_approx, "py_point")(lambda Z, order: zonotope(Z.center))
        self.assertEqual(Z.reduce_under_approx("py_point", 1).generators.shape[0], 0)
        self.assertIn("py_point", cora.choices("Zonotope.reduce_under_approx", "method"))
        with self.assertRaisesRegex(ValueError, "leaves the box"):
            Z.reduce_under_approx(lambda Z: zonotope([0, 0], [[9, 0]]), 1)

    def test_polytope(self):
        P = Polytope(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
        self.assertIs(type(P.reduce(1, lambda P: P)), Polytope)
        cora.register(Polytope.reduce, "py_same")(lambda P, order: P)
        self.assertIs(type(P.reduce(1, "py_same")), Polytope)
        with self.assertRaisesRegex(ValueError, "has to return a Polytope"):
            P.reduce(1, lambda P: 1)

    def test_shared_zonotope_reduction(self):
        # the reductions of a constrained zonotope and a bundle are those of Zonotope.reduce
        Z = zonotope([0, 0], [[1, 0], [0, 1], [0.5, 0.5]])
        cora.register(Zonotope.reduce, "py_shared")(lambda Z, order: Z.interval().zonotope())
        cz = cora.sets.ConZonotope(Z)
        self.assertEqual(cz.reduce(1, "py_shared").generators.shape[0], 2)
        bundle = cora.sets.ZonoBundle([Z, Z])
        self.assertEqual(len(bundle.reduce(1, "py_shared").zonotopes), 2)

class TestOwnContractionsAndBounds(unittest.TestCase):
    def setUp(self):
        # (a1 + a2, a1 a2) with a1 + a2 = 0
        self.S = cora.sets.ConPolyZono([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [[1, 0], [0, 1]],
                                       [[1.0, 1.0]], [0.0], [[1, 0], [0, 1]])

    def test_contraction(self):
        seen = []

        def keep(A, b, EC, D):
            seen.append(np.asarray(A).shape)
            return D

        self.assertFalse(self.S.is_empty_by_contraction(keep))
        self.assertTrue(self.S.is_empty_by_contraction(lambda A, b, EC, D: None))
        self.assertTrue(seen)
        # registered once, a contraction is one of every operation that contracts
        cora.register(cora.sets.ConPolyZono.rescale, "py_keep")(keep)
        for operation in ["rescale", "zonotope"]:
            getattr(self.S, operation)("py_keep")
            self.assertIn("py_keep", cora.choices(f"ConPolyZono.{operation}", "method"))
        self.S.con_zonotope("all", "py_keep")
        self.S.polytope("all", keep)
        with self.assertRaisesRegex(ValueError, "inside the domain"):
            wide = cora.sets.Interval([-2.0, -2.0], [2.0, 2.0])
            self.S.rescale(lambda A, b, EC, D: wide)

    def test_range(self):
        box = cora.sets.Interval([-9.0, -9.0], [9.0, 9.0])
        self.assertEqual(self.S.interval(lambda S: box).sup[0], 9.0)
        # along a direction, and the upper bound that three operations share
        d = np.array([1.0, 0.0])
        own = lambda S, d: cora.sets.Interval([-7.0], [7.0])
        self.assertEqual(float(np.asarray(self.S.support_function(d, "upper", own)).item()), 7.0)
        cora.register(cora.sets.PolyZonotope.support_function, "py_five")(lambda S, d: 5.0)
        P = cora.sets.PolyZonotope([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], None, [[1, 0], [0, 1]])
        self.assertEqual(float(np.asarray(P.support_function(d, "upper", "py_five")).item()), 5.0)
        P.ellipsoid("py_five")
        self.S.ellipsoid("py_five")
        with self.assertRaisesRegex(ValueError, "below the value"):
            P.support_function(d, "upper", lambda S, d: -5.0)

class TestOwnContainment(unittest.TestCase):
    def test_own_test(self):
        Z = zonotope([0, 0], [[1, 0], [0, 1]])
        inner, far = zonotope([0, 0], [[0.5, 0]]), np.array([9.0, 9.0])
        sets = [Z, cora.sets.ConZonotope(Z), cora.sets.ZonoBundle([Z, Z]), Z.interval().polytope()]
        for S in sets:
            name = type(S).__name__
            # the answer of the own test is taken, for a point, several points and a set
            self.assertIs(S.contains(np.zeros(2), lambda S, p: False), False)
            np.testing.assert_array_equal(
                S.contains(np.zeros((3, 2)), lambda S, p: np.ones(3, bool)), np.ones(3, bool))
            self.assertIs(S.contains(inner, lambda S, p: True), True)
            with self.assertRaisesRegex(ValueError, "flag"):
                S.contains(np.zeros((3, 2)), lambda S, p: True)
            if name != "Polytope":
                # said to be inside, but outside the box of the set
                with self.assertRaisesRegex(ValueError, "box"):
                    S.contains(far, lambda S, p: True)
            cora.register(type(S).contains, "py_never")(lambda S, p: False)
            self.assertIs(S.contains(inner, "py_never"), False)
            self.assertIn("py_never", cora.choices(f"{name}.contains", "method"))
            # a built-in test is what it was
            self.assertTrue(S.contains(np.zeros(2), "exact"))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
