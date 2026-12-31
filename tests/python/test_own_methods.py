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


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
