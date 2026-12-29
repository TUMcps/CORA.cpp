"""test_linear_sys_dynamics - the vector field A x + B u of a linear system at points, in Python

An autonomous system takes no input, a system with B takes one input per point or one for all; a
point of another dimension raises.
"""

# Authors:       Claude Sonnet 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Mark Wetzlinger
# CORA: contDynamics/@linearSys/getfcn.m
# CORA: contDynamics/@contDynamics/contDynamics.m
# PROPERTY: contDynamics/@contDynamics/contDynamics.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.errors import DimensionMismatch


class Dynamics(unittest.TestCase):
    # every test runs on the Eigen backend
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.A = [[0.0, 1.0], [-1.0, 0.0]]

    # an autonomous system takes no input
    def test_autonomous(self):
        sys = cora.dynamics.LinearSys(self.A)
        np.testing.assert_allclose(np.asarray(sys.dynamics(np.array([1.0, 2.0]))), [2.0, -1.0])
        points = np.array([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(np.asarray(sys.dynamics(points)), [[2.0, -1.0], [4.0, -3.0]])

    # one input for all points, or one per point
    def test_inputs(self):
        sys = cora.dynamics.LinearSys(self.A, [[0.0], [1.0]])
        one = sys.dynamics(np.array([1.0, 2.0]), np.array([3.0]))
        np.testing.assert_allclose(np.asarray(one), [2.0, 2.0])
        points = np.array([[1.0, 2.0], [3.0, 4.0]])
        got = sys.dynamics(points, np.array([[3.0], [5.0]]))
        np.testing.assert_allclose(np.asarray(got), [[2.0, 2.0], [4.0, 2.0]])

    # random systems are named after their class, keep their dimensions and evaluate A x + B u
    def test_random_systems(self):
        rng = np.random.default_rng(5)
        for n, m in [(1, 1), (2, 3), (3, 2)]:
            A, B = rng.standard_normal((n, n)), rng.standard_normal((n, m))
            sys = cora.dynamics.LinearSys(A, B)
            self.assertEqual((sys.name, sys.dim, sys.input_dim), ("LinearSys", n, m))
            x, u = rng.standard_normal((4, n)), rng.standard_normal((4, m))
            got = np.asarray(sys.dynamics(x, u))
            np.testing.assert_allclose(got, x @ A.T + u @ B.T, atol=1e-12)

    # a point of another dimension raises
    def test_refusal(self):
        sys = cora.dynamics.LinearSys(self.A, [[0.0], [1.0]])
        with self.assertRaises(DimensionMismatch):
            sys.dynamics(np.array([1.0]), np.array([3.0]))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
