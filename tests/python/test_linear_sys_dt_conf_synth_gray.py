"""test_linear_sys_dt_conf_synth_gray - conf_synth_gray in Python.

The bindings forward: the parameter of A is moved from 0.6 towards the data of 0.9 (fixed seed) and
the sets of the result conform.
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Laura Luetzow
# CORA: contDynamics/@linearSysDT/confSynth_gray.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


def aux_sys(p):
    return cora.dynamics.LinearSysDT(np.array([[p[0], 0.1], [-0.1, 0.9]]),
                                     0.1,
                                     B=np.array([[0.0], [0.1]]))


class ConfSynthGray(unittest.TestCase):
    def test_parameter(self):
        X0 = cora.sets.Zonotope(np.zeros(2), 0.05 * np.eye(2))
        rng = cora.Rng(5)
        suite = cora.dynamics.create_test_suite(
            aux_sys([0.9]), X0, 6, 4, 3,
            input_set=cora.sets.Zonotope(np.zeros(1), np.eye(1)), rng=rng)
        p, sys, result, evaluations = cora.dynamics.conf_synth_gray(
            aux_sys, suite, X0, [0.6], [0], [0.5], [1.2], constraints="half")
        self.assertTrue(result.feasible)
        self.assertGreater(evaluations, 1)
        self.assertLess(abs(p[0] - 0.9), 0.1)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
