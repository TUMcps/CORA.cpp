"""test_zonotope_reduce_adaptive - Zonotope.reduce_adaptive in Python: the share decides what is boxed

The generators of metrics 1, 0.4 and 0.01 of tests/sets/zonotope/test_zonotope_reduce_adaptive.cpp:
no share keeps them and adds a zero box, a small one boxes the third, a share of 1 leaves the box.
"""

# Authors:       Claude Opus 5.5
# Written:       16-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Mark Wetzlinger
# CORA: contSet/@zonotope/private/priv_reduceAdaptive.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class ReduceAdaptive(unittest.TestCase):
    def setUp(self):
        self.Z = cora.sets.Zonotope(np.array([1.0, 2.0]), np.array([[1.0, 1.0], [0.5, -0.4], [0.3, 0.01]]))

    def test_no_share_keeps_every_generator(self):
        G = np.asarray(self.Z.reduce_adaptive(0.0).generators)
        np.testing.assert_allclose(G[:3], np.asarray(self.Z.generators))
        np.testing.assert_allclose(G[3:], np.zeros((2, 2)))

    def test_a_small_share_boxes_the_least_generator(self):
        G = np.asarray(self.Z.reduce_adaptive(0.05).generators)
        np.testing.assert_allclose(G, [[1.0, 1.0], [0.5, -0.4], [0.3, 0.0], [0.0, 0.01]])

    def test_a_share_of_one_leaves_the_box(self):
        R = self.Z.reduce_adaptive(1.0)
        np.testing.assert_allclose(np.asarray(R.generators), [[1.8, 0.0], [0.0, 1.41]])
        np.testing.assert_allclose(np.asarray(R.center), [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
