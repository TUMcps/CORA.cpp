"""test_polytope_polynomial_conversions - polynomial forms of polytopes and their relatives
"""

# Authors:       Claude Sonnet 5.6
# Written:       24-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contSet/@polytope/conPolyZono.m
# CORA: contSet/@polytope/polyZonotope.m
# CORA: contSet/@conZonotope/polyZonotope.m
# CORA: contSet/@zonoBundle/polyZonotope.m
# CORA: contSet/@polyZonotope/polyZonotope.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class PolytopeConversions(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    # the interval [1, 3] has the center 2 and one generator, a point has none
    def test_the_poly_zonotope_of_an_interval_and_a_point(self):
        line = segment().poly_zonotope()
        np.testing.assert_allclose(np.ravel(line.center), [2.0])
        np.testing.assert_allclose(np.abs(np.ravel(line.generators)), [1.0])
        # the rows 1 <= x <= 1 and 2 <= y <= 2
        A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        P = cora.sets.Polytope(A, np.array([1.0, -1.0, 2.0, -2.0]))
        point = cora.sets.PolyZonotope(P)
        np.testing.assert_allclose(np.ravel(point.center), [1.0, 2.0])

    # the constrained polynomial zonotope, by the method and by the constructor
    def test_the_con_poly_zono(self):
        self.assertEqual(segment().con_poly_zono().dim, 1)
        self.assertEqual(cora.sets.ConPolyZono(segment()).dim, 1)

    # an unbounded set has neither form
    def test_an_unbounded_polytope_is_refused(self):
        with self.assertRaises(cora.errors.SpecialError):
            cora.sets.Polytope.inf(2).poly_zonotope()
        with self.assertRaises(cora.errors.SpecialError):
            cora.sets.Polytope.inf(2).con_poly_zono()

    # a constrained zonotope and a bundle go through their polytopes
    def test_constrained_zonotope_and_bundle(self):
        cz = cora.sets.ConZonotope(np.array([2.0]), np.array([[1.0]]))
        np.testing.assert_allclose(np.ravel(cz.poly_zonotope().center), [2.0])
        np.testing.assert_allclose(np.ravel(cora.sets.ZonoBundle(cz).poly_zonotope().center), [2.0])


# the rows x <= 3 and -x <= -1
def segment():
    return cora.sets.Polytope(np.array([[1.0], [-1.0]]), np.array([3.0, -1.0]))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
