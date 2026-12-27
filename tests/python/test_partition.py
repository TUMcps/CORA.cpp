"""test_partition - the grid partition (cora.dynamics.Partition)
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: discrDynamics/@partition/partition.m
# CORA: discrDynamics/@partition/nrOfCells.m
# CORA: discrDynamics/@partition/cellSegments.m
# CORA: discrDynamics/@partition/cellIndices.m
# CORA: discrDynamics/@partition/cellIntervals.m
# CORA: discrDynamics/@partition/cellZonotopes.m
# CORA: discrDynamics/@partition/cellPolytopes.m
# CORA: discrDynamics/@partition/cellCenter.m
# CORA: discrDynamics/@partition/intersectingCells.m
# CORA: discrDynamics/@partition/exactIntersectingCells.m
# CORA: discrDynamics/@partition/display.m
# CORA: discrDynamics/@partition/plot.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import Partition
from cora.sets import Interval, Zonotope


class Grid(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.C = Partition(Interval([0.0, 0.0], [2.0, 3.0]), [2, 3])

    def test_constructors(self):
        self.assertEqual(self.C.dividers, [[0, 1, 2], [0, 1, 2, 3]])
        self.assertEqual(Partition(np.array([[0.0, 2.0], [0.0, 3.0]]), [2, 3]).dividers, self.C.dividers)
        self.assertEqual(Partition(self.C.dividers).nr_of_cells(), 6)
        self.assertEqual(Partition(self.C).dim, 2)
        self.assertEqual(self.C.nr_of_segments, [2, 3])
        np.testing.assert_allclose(self.C.intervals().sup, [2, 3])
        with self.assertRaises(cora.CORAError):
            Partition([[1.0, 0.0]])

    # numbers, segments and sets of cells
    def test_cells(self):
        self.assertEqual(self.C.cell_segments([0, 5]), [[0, 0], [1, 2]])
        self.assertEqual(self.C.cell_indices([[1, 2], [2, 0]]), [5, -1])
        self.assertEqual(len(self.C.cell_intervals()), 6)
        self.assertEqual(len(self.C.cell_zonotopes([1])), 1)
        self.assertEqual(len(self.C.cell_polytopes([1, 2])), 2)
        np.testing.assert_allclose(self.C.cell_center([5])[0], [1.5, 2.5])

    # cells that a set meets, and its shares
    def test_queries(self):
        found = self.C.intersecting_cells(Zonotope([0.5, 0.5], [[0.1, 0.1]]))
        self.assertEqual(found.cells, [0])
        self.assertFalse(found.error)
        self.assertEqual(self.C.intersecting_cells(np.array([9.0, 1.0])).segments, [[-1, -1]])
        shares = self.C.exact_intersecting_cells(Interval([-1.0, 0.0], [1.0, 1.0]))
        self.assertEqual(shares.cells, [-1, 0])
        np.testing.assert_allclose(shares.shares[:2], [0.5, 0.5])

    def test_display_and_plot(self):
        self.assertIn("6 cells", self.C.display())
        fig = cora.plotting.subplots(1, 1)
        cora.plotting.plot(self.C, ax=fig[0, 0])
        cora.plotting.plot(self.C, ax=fig[0, 0], cells=[0, 1])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
