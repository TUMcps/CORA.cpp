"""test_matrix_set_members - size, shape, random points, display, printing and plots of matrix sets
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Tobias Ladner
# CORA: matrixSet/@matZonotope/dim.m
# CORA: matrixSet/@matZonotope/size.m
# CORA: matrixSet/@matZonotope/isempty.m
# CORA: matrixSet/@matZonotope/reshape.m
# CORA: matrixSet/@matZonotope/randPoint.m
# CORA: matrixSet/@matZonotope/display.m
# CORA: matrixSet/@matZonotope/getPrintSetInfo.m
# CORA: matrixSet/@matZonotope/plot.m
# CORA: matrixSet/@intervalMatrix/size.m
# CORA: matrixSet/@intervalMatrix/isempty.m
# CORA: matrixSet/@intervalMatrix/randPoint.m
# CORA: matrixSet/@intervalMatrix/plot.m
# CORA: matrixSet/@matrixSet/printSet.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.sets import Interval, Zonotope


class MatrixSetMembers(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.Z = Zonotope.matrix(np.zeros((2, 3)), np.ones((2, 2, 3)))
        self.A = Interval.matrix(np.array([[-1.0, 0.0]]), np.array([[2.0, 1.0]]))

    def test_sizes(self):
        self.assertEqual(self.Z.elem_shape, [2, 3])
        self.assertEqual(self.Z.dim, 6)
        self.assertEqual(self.Z.reshape(3, 2).elem_shape, [3, 2])
        self.assertEqual(self.A.inf.shape, (1, 2))
        # as many entries as before
        with self.assertRaises(cora.CORAError):
            self.Z.reshape(4, 4)

    # random points of both sets, standard and extreme
    def test_random_points(self):
        rng = cora.Rng(1)
        self.assertEqual(self.Z.rand_point(5, rng=rng).shape, (5, 2, 3))
        self.assertEqual(self.Z.rand_point(5, "extreme").shape, (5, 2, 3))
        P = self.A.rand_point(30, rng=rng)
        self.assertEqual(P.shape, (30, 1, 2))
        self.assertTrue(np.all(P >= self.A.inf) and np.all(P <= self.A.sup))
        E = self.A.rand_point(30, "extreme", rng)
        self.assertTrue(np.all((E == self.A.inf) | (E == self.A.sup)))
        self.assertEqual(Interval([0.0], [1.0]).rand_point(3).shape, (3, 1))

    def test_text_and_plots(self):
        self.assertIn("matrices", self.Z.display())
        self.assertIn("Zonotope.matrix(", cora.print_code(self.Z))
        self.assertIn("Interval.matrix(", cora.print_code(self.A))
        fig = cora.plotting.subplots(1, 1)
        cora.plotting.plot(self.Z, dims=(0, 3), ax=fig[0, 0])
        cora.plotting.plot(self.A.mat_polytope(), ax=fig[0, 0])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
