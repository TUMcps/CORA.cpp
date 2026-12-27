"""test_matrix_polytope - matrix polytopes (cora.sets.Polytope.matrix) and the conversions to them

The constructor, the accessors, the operators, the conversions, the powers and the exponential.
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Tobias Ladner
# CORA: matrixSet/@matPolytope/matPolytope.m
# CORA: matrixSet/@matPolytope/dim.m
# CORA: matrixSet/@matPolytope/size.m
# CORA: matrixSet/@matPolytope/numverts.m
# CORA: matrixSet/@matPolytope/vertices.m
# CORA: matrixSet/@matPolytope/polytope.m
# CORA: matrixSet/@matPolytope/plot.m
# CORA: matrixSet/@matPolytope/display.m
# CORA: matrixSet/@matPolytope/getPrintSetInfo.m
# CORA: matrixSet/@matPolytope/isempty.m
# CORA: matrixSet/@matPolytope/intervalMatrix.m
# CORA: matrixSet/@matPolytope/matZonotope.m
# CORA: matrixSet/@matPolytope/mtimes.m
# CORA: matrixSet/@matPolytope/plus.m
# CORA: matrixSet/@matPolytope/simplePlus.m
# CORA: matrixSet/@matPolytope/mpower.m
# CORA: matrixSet/@matPolytope/expm.m
# CORA: matrixSet/@matPolytope/expmInd.m
# CORA: matrixSet/@matPolytope/expmIndMixed.m
# CORA: contSet/@polytope/matPolytope.m
# CORA: matrixSet/@matZonotope/matPolytope.m
# CORA: matrixSet/@intervalMatrix/matPolytope.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import mat_exp
from cora.sets import Interval, Polytope, Zonotope


W = np.array([[[1.0, 2.0], [0.0, 1.0]], [[1.0, 3.0], [-1.0, 2.0]]])


class MatrixPolytope(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        # CORA's cell array of vertices is a list of matrices
        self.A = Polytope.matrix([W[0], W[1]])

    def test_accessors(self):
        self.assertEqual(self.A.elem_rank, 2)
        self.assertEqual(self.A.elem_shape, [2, 2])
        self.assertEqual(self.A.dim, 4)
        # the matrices as given, and stacked column by column
        np.testing.assert_allclose(self.A.vertex_matrices(), W)
        np.testing.assert_allclose(self.A.stacked().V, [[1, 0, 2, 1], [1, -1, 3, 2]])
        self.assertIn("matrices", self.A.display())
        self.assertFalse(self.A.representsa("emptySet"))
        self.assertTrue(Polytope.matrix(np.zeros((0, 2, 2))).representsa("emptySet"))
        np.testing.assert_allclose(self.A.interval_matrix().inf, [[1, 2], [-1, 1]])
        fig = cora.plotting.subplots(1, 1)
        cora.plotting.plot(self.A, dims=(0, 2), ax=fig[0, 0])

    def test_operators(self):
        M = np.array([[2.0, 0.0], [0.0, -1.0]])
        np.testing.assert_allclose((M @ self.A).vertex_matrices(), M @ W)
        # maps from the right, scaling and shifts
        np.testing.assert_allclose((self.A @ M).vertex_matrices(), W @ M)
        np.testing.assert_allclose(self.A.matmul_right(M).vertex_matrices(), W @ M)
        np.testing.assert_allclose((2.0 * self.A).vertex_matrices(), 2 * W)
        np.testing.assert_allclose((self.A + M).vertex_matrices(), W + M)
        np.testing.assert_allclose((M + self.A).vertex_matrices(), W + M)
        np.testing.assert_allclose((self.A + 1.0).vertex_matrices(), W + 1)
        # sums and products of two sets
        S = self.A + self.A
        # the second summand varies fastest
        self.assertEqual(S.vertex_matrices().shape, (4, 2, 2))
        np.testing.assert_allclose(S.vertex_matrices()[1], W[0] + W[1])
        # the operators of two sets
        P = self.A @ self.A
        np.testing.assert_allclose(P.vertex_matrices()[1], W[0] @ W[1])
        # matmul is @
        np.testing.assert_allclose(self.A.matmul(self.A).vertex_matrices(), P.vertex_matrices())
        # a polytope of vectors is no summand
        with self.assertRaises(cora.CORAError):
            self.A + Polytope(np.array([[1.0, 2.0]]))

    # a polytope of vectors behaves as before
    def test_vectors_unchanged(self):
        # maps of a vector polytope from both sides
        P = Polytope(np.array([[1.0, 2.0], [3.0, 4.0]]))
        M = np.array([[1.0, 1.0], [0.0, 1.0]])
        np.testing.assert_allclose((P @ M).V, P.V @ M)
        np.testing.assert_allclose((M @ P).V, P.V @ M.T)

    # to the other matrix sets and back
    def test_conversions(self):
        Z = self.A.mat_zonotope()
        self.assertEqual(Z.elem_shape, [2, 2])
        self.assertEqual(
            Polytope(np.array([[1.0, 2.0]])).mat_polytope().vertex_matrices().shape, (1, 2, 1)
        )
        corners = Zonotope.matrix(np.zeros((1, 2)), np.array([[[1.0, 1.0]]])).mat_polytope()
        np.testing.assert_allclose(corners.vertex_matrices(), [[[-1, -1]], [[1, 1]]])
        box = Interval.matrix(np.array([[0.0]]), np.array([[1.0]])).mat_polytope()
        np.testing.assert_allclose(box.vertex_matrices(), [[[0]], [[1]]])

    # powers and exponentials
    def test_exponential(self):
        np.testing.assert_allclose(
            mat_exp.matrix_power(self.A, 0).vertex_matrices(), [np.eye(2)]
        )
        self.assertEqual(mat_exp.matrix_power(self.A, 2).vertex_matrices().shape, (4, 2, 2))
        small = Polytope.matrix(0.1 * W)
        E = mat_exp.expm(small, 4)
        np.testing.assert_allclose(mat_exp.expm_independent(small, 4).stacked().V, E.stacked().V)
        parts = mat_exp.expm_independent_mixed(small, 2, 5)
        self.assertEqual(parts.enclosure.elem_shape, [2, 2])
        self.assertEqual(parts.remainder.inf.shape, (2, 2))
        self.assertEqual(mat_exp.expm(Polytope.matrix(np.zeros((1, 1, 1)))).elem_shape, [1, 1])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
