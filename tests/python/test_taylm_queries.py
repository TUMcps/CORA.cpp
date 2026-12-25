"""test_taylm_queries - level sets of polytopes and the queries of Taylor models
"""

# Authors:       Claude Sonnet 5.6
# Written:       24-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Adrian Kulmburg, Niklas Kochdumper, Maximilian Perschl
# CORA: contSet/@polytope/levelSet.m
# CORA: contSet/@taylm/empty.m
# CORA: contSet/@taylm/representsa.m
# CORA: contSet/@taylm/supportFunc_.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Queries(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    # one function per row
    def test_the_level_set_of_a_polytope(self):
        P = cora.sets.Polytope(np.array([[1.0, 2.0]]), np.array([3.0]))
        self.assertEqual(P.level_set().dim, 2)

    # the box [1, 3], a constant and the empty models
    def test_the_taylor_models(self):
        T = cora.sets.Taylm.from_interval(cora.sets.Interval(np.array([1.0]), np.array([3.0])))
        dir = np.array([2.0])
        self.assertAlmostEqual(cora.sets.Taylm.support_function(T, dir), 6.0)
        self.assertAlmostEqual(cora.sets.Taylm.support_function(T, dir, "lower"), 2.0)
        self.assertFalse(cora.sets.Taylm.representsa(T, "point"))
        self.assertTrue(cora.sets.Taylm.representsa(cora.sets.Taylm.empty(2), "emptySet"))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
