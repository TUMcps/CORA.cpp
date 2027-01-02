"""test_polygon_operations - mink_diff, compact, lift and project_high_dim of a polygon in Python"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   01-January-2027
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Tobias Ladner
# CORA: contSet/@polygon/minkDiff.m
# CORA: contSet/@polygon/compact_.m
# CORA: contSet/@polygon/lift_.m
# CORA: contSet/@polygon/projectHighDim_.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class PolygonOperations(unittest.TestCase):
    def test_mink_diff_compact_lift_and_project(self):
        square = box(0, 0, 4, 4)
        difference = square.mink_diff(box(-1, -1, 1, 1))
        self.assertAlmostEqual(difference.volume(), 4.0)
        self.assertLessEqual(len(square.compact("douglasPeucker", 0.01).vertices()), 5)
        self.assertTrue(same(box(0, 0, 2, 1).lift(2, [1, 0]), box(0, 0, 1, 2)))
        self.assertTrue(same(square.project_high_dim(2, [0, 1]), square))
        with self.assertRaises(cora.errors.WrongValue):
            square.compact("zeros")
        # a negative distance shrinks
        self.assertAlmostEqual(square.expand_boundaries(-1).volume(), 4.0)


def same(P, Q):
    """Whether two polygons hold the same region."""
    return P.set_difference(Q).volume() < 1e-9 and Q.set_difference(P).volume() < 1e-9


def box(x0, y0, x1, y1):
    return cora.sets.Polygon(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float))


# ----------------------------------------  END OF CODE  ----------------------------------------- #
