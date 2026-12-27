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


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
