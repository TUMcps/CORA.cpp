"""test_getfcn - the right-hand sides of nonlinear and differential-algebraic systems at points
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: contDynamics/@nonlinearSys/getfcn.m
# CORA: contDynamics/@nonlinDASys/getfcn.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class GetFcn(unittest.TestCase):
    def test_nonlinear_systems(self):
        sys = cora.dynamics.NonlinearSys(lambda x: [x[1], -x[0] * x[0]], 2)
        np.testing.assert_allclose(sys.dynamics(np.array([2.0, 3.0])), [3.0, -4.0])

    def test_differential_algebraic_systems(self):
        sys = cora.dynamics.NonlinDASys(lambda x, y, u: [-1 * x[0] + y[0]],
                                        lambda x, y, u: [y[0] - x[0] ** 2], 1)
        x, y = np.array([2.0]), np.array([1.0])
        np.testing.assert_allclose(sys.dynamics(x, y=y), [-1.0])
        np.testing.assert_allclose(sys.constraints(x, y), [-3.0])
        with self.assertRaises(cora.errors.WrongValue):
            sys.dynamics(x)


# ----------------------------------------  END OF CODE  ----------------------------------------- #
