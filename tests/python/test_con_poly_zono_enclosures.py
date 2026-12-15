"""test_con_poly_zono_enclosures - ConPolyZono enclosures, quad_map and rescale in Python.
"""

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contSet/@conPolyZono/conZonotope.m
# CORA: contSet/@conPolyZono/polytope.m
# CORA: contSet/@conPolyZono/ellipsoid.m
# CORA: contSet/@conPolyZono/quadMap.m
# CORA: contSet/@conPolyZono/rescale.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Enclosures(unittest.TestCase):
    # the constrained zonotope, the polytope and the ellipsoid contain the set
    def test_enclosures(self):
        S, x = known(), points()
        self.assertTrue(S.con_zonotope().polytope().contains(x, "exact", 1e-8).all())
        self.assertTrue(S.con_zonotope("extend", "none").polytope().contains(x, "exact", 1e-8).all())
        self.assertTrue(S.polytope("linearize").contains(x, "exact", 1e-8).all())
        self.assertTrue(S.ellipsoid().contains(x, "exact", 1e-8).all())
        with self.assertRaises(cora.errors.WrongValue):
            S.con_zonotope("x")


class Maps(unittest.TestCase):
    # quad_map keeps the constraint; rescale keeps the points in the enclosure
    def test_maps(self):
        S = known()
        R = S.quad_map([np.eye(2)])
        self.assertEqual(R.dim, 1)
        self.assertEqual(R.A.shape[0], 1)
        box = S.rescale().interval()
        x = points()
        self.assertTrue(np.all(x >= np.asarray(box.inf) - 1e-9))
        self.assertTrue(np.all(x <= np.asarray(box.sup) + 1e-9))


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


def points():
    """Points of known(): a1 in [0.2, 1], a2 = 2 a1 - 1.4, b in {-1, 0, 1}."""
    rows = []
    for a1 in np.linspace(0.2, 1.0, 9):
        a2 = 2 * a1 - 1.4
        for b in (-1.0, 0.0, 1.0):
            rows.append([1 + a1 + 0.25 * b, 0.5 * a1 + a1 * a2**2])
    return np.array(rows)


# ===========================================  MAIN  =========================================== #


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------  END OF CODE  ----------------------------------------- #
