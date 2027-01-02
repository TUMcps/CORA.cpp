"""test_zonotope_ids - the identifiers of the generators of a zonotope in Python

Equal identifiers are the same factor: exact_plus adds them, the conversions keep them.
"""

# Authors:       Claude Sonnet 5.6
# Written:       01-January-2027
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: MATLAB CORA's zonotopes have no identifiers
# PROPERTY: contSet/@zonotope/exactPlus.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.sets import PolyZonotope, Zonotope


def point(Z, factors, rng):
    """The point of Z for the factors by identifier; a new one is drawn in [-1, 1]."""
    b = [factors.setdefault(i, rng.uniform(-1, 1)) for i in Z.ids]
    return np.asarray(Z.center) + np.asarray(b) @ np.asarray(Z.generators)


class Identifiers(unittest.TestCase):
    def setUp(self):
        self.Z = Zonotope([1.0, 2.0], [[1.0, 0.0], [0.5, 1.0], [0.0, 2.0]], id=[5, 3, 9])

    def test_accessors(self):
        plain = Zonotope([0.0], [[1.0]])
        self.assertEqual(self.Z.id, [5, 3, 9])
        self.assertEqual(self.Z.ids, [5, 3, 9])
        self.assertIsNone(plain.id)
        # printed code names the identifiers only where there are some
        self.assertIn("id=[5, 3, 9]", cora.print_code(self.Z))
        self.assertNotIn("id=", cora.print_code(plain))
        image = Zonotope(np.zeros((2, 2)), np.zeros((1, 2, 2)), elem_shape=(2, 2), id=[4])
        self.assertEqual(image.id, [4])
        for bad in ([1], [1, 1]):
            with self.assertRaises(cora.errors.WrongInputInConstructor):
                Zonotope([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], id=bad)

    def test_same_factors(self):
        rng = np.random.default_rng(5)
        M = np.array([[2.0, 1.0], [0.0, -1.0]])
        R = self.Z.linear_map(M) + np.array([1.0, 0.0])
        self.assertEqual(R.ids, self.Z.ids)
        factors = {}
        # the image of the point is the point of the image
        np.testing.assert_allclose(point(R, factors, rng), M @ point(self.Z, factors, rng) + [1, 0])
        # Z - Z is zero by the identifiers, also after plus and the conversion there and back
        back = Zonotope(PolyZonotope(self.Z))
        self.assertEqual(back.ids, self.Z.ids)
        for a in (self.Z, self.Z + self.Z):
            zero = a.exact_plus(-a)
            np.testing.assert_allclose(zero.generators, 0, atol=1e-12)
        np.testing.assert_allclose(self.Z.exact_plus(-back).generators, 0, atol=1e-12)
        # one set without identifiers needs k
        with self.assertRaises(cora.errors.WrongValue):
            self.Z.exact_plus(Zonotope([0.0, 0.0], [[1.0, 0.0]]))
        self.assertEqual(self.Z.exact_plus(Zonotope([0.0, 0.0], [[1.0, 0.0]]), 1).generators.shape[0], 3)

    def test_reduce(self):
        rng = np.random.default_rng(8)
        Z = Zonotope([0.0, 0.0], rng.standard_normal((6, 2)), id=list(range(11, 17)))
        for method in ("girard", "pca", "combastel", "methA"):
            R = Z.reduce(method, 2)
            self.assertGreater(len(set(R.ids) & set(Z.ids)), 0, method)
            S = R.exact_plus(-Z)
            for _ in range(10):
                factors = {}
                b = point(Z, factors, rng)
                # the generators of Z's identifiers at these factors, the others free
                tied = np.array([i in factors for i in S.ids])
                G = np.asarray(S.generators)
                center = S.center + np.array([factors[i] for i in np.array(S.ids)[tied]]) @ G[tied]
                self.assertTrue(Zonotope(center, G[~tied]).contains(b - b, tol=1e-7), method)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
