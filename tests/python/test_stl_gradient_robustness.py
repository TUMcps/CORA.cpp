"""test_stl_gradient_robustness - the gradient of the smooth robustness in Python.

The binding returns the value and the gradient of the shape of the states.
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: specification/@stl/gradientRobustness.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class GradientRobustness(unittest.TestCase):
    def test_value_and_gradient(self):
        x = cora.specification.StlExpr.variables("x", 1)[0]
        phi = (x < 2.0).globally(cora.specification.StlInterval(0.0, 1.0))
        value, grad = phi.gradient_robustness(np.array([[1.0], [3.0]]), [0.0, 1.0])
        # the softmin of 1 and -1
        weight = np.exp([-1.0, 1.0])
        weight /= weight.sum()
        self.assertAlmostEqual(value, float(weight @ [1.0, -1.0]))
        self.assertEqual(np.asarray(grad).shape, (2, 1))
        self.assertLess(float(np.asarray(grad).sum()), 0.0)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
