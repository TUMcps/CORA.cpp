"""test_atomic_proposition - atomic propositions in Python.
"""

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Benedikt Seidl
# CORA: specification/atomicProposition.m:atomicProposition
# CORA: specification/atomicProposition.m:canBeFalse
# CORA: specification/atomicProposition.m:canBeTrue
# CORA: specification/atomicProposition.m:containsLoc
# CORA: specification/atomicProposition.m:evaluatePoint

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


sp = cora.specification


class AtomicPropositions(unittest.TestCase):
    def setUp(self):
        # CORA's generator matrix, one generator per column, here per row
        G = np.array([[1, 1, 1], [1, -1, 0], [0, 1, 1]], dtype=float).T
        self.set1 = cora.sets.Zonotope(np.array([1.0, 1.0, 1.0]), G)
        self.set2 = cora.sets.Zonotope(np.array([-7.0, 1.0, 4.0]), G)

    def test_construction(self):
        ap = sp.AtomicProposition(cora.sets.Polytope(np.array([[0.0, 1.0, 0.0]]), np.array([3.0])))
        self.assertEqual(ap.dims, [0, 1, 2])
        self.assertEqual(ap.locs, [])
        self.assertEqual(ap.set.dim, 3)
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            sp.AtomicProposition(cora.sets.Polytope(np.array([[0.0, 1.0, 0.0]]), np.array([3.0])), dims=[0])

    def test_cora_cases(self):
        # CORA's test: the polytopes y <= 3, x >= 2 and x + z >= 9, the ellipsoid on the dimensions 0 and 2
        ap1 = sp.AtomicProposition(cora.sets.Polytope(np.array([[0.0, 1.0, 0.0]]), np.array([3.0])))
        self.assertTrue(ap1.can_be_true(self.set1))
        self.assertFalse(ap1.can_be_false(self.set1))
        ap2 = sp.AtomicProposition(cora.sets.Polytope(np.array([[-1.0, 0.0, 0.0]]), np.array([-2.0])))
        ap3 = sp.AtomicProposition(cora.sets.Polytope(np.array([[-1.0, 0.0, -1.0]]), np.array([-9.0])))
        E = cora.sets.Ellipsoid(np.array([1.0, 2.0]), np.array([[13.0, 7.0], [7.0, 5.0]]))
        ap4 = sp.AtomicProposition(E, dims=[0, 2])
        self.assertTrue(ap2.can_be_true(self.set1) and ap2.can_be_false(self.set1))
        self.assertFalse(ap3.can_be_true(self.set1))
        self.assertTrue(ap3.can_be_false(self.set1))
        self.assertTrue(ap4.can_be_false(self.set2))

    def test_locations_and_points(self):
        ap = sp.AtomicProposition(cora.sets.Ellipsoid(np.eye(1)), locs=[1, 4])
        self.assertTrue(ap.contains_loc(4))
        self.assertFalse(ap.contains_loc(0))
        self.assertTrue(ap.evaluate_point(np.array([0.5]), 4))
        self.assertFalse(ap.evaluate_point(np.array([0.5]), 2))
        self.assertTrue(ap.can_be_false(cora.sets.Interval(np.array([0.0]), np.array([0.1])), 2))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
