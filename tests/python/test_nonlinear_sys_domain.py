"""test_nonlinear_sys_domain - NonlinearSys.reach refuses dynamics that leave their domain, in Python.
"""

# Authors:       Claude Sonnet 5.6
# Written:       22-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
# CORA: contDynamics/@contDynamics/reach.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora


def box(center, radius):
    return cora.sets.Zonotope(cora.Tensor([center]), cora.Tensor([[radius]]))


class Domain(unittest.TestCase):
    def test_tan_and_a_division_are_served(self):
        sys = cora.dynamics.NonlinearSys(lambda x: [cora.tensor.tan(x[0]) / (2 + x[0])], 1)
        reach_set = sys.reach(box(0.5, 1 / 32), t_final=1 / 16, alg="linearization", time_step=1 / 64)
        self.assertEqual(len(reach_set.time_interval), 4)

    def test_a_divisor_that_holds_0_is_named(self):
        sys = cora.dynamics.NonlinearSys(lambda x: [-1 / x[0]], 1)
        with self.assertRaises(cora.errors.OutOfDomain) as caught:
            sys.reach(box(0.0, 0.5), t_final=0.1, alg="linearization", time_step=0.01)
        self.assertIn("domain of a division", str(caught.exception))
        self.assertIn("x1", str(caught.exception))

    def test_a_log_on_its_boundary_is_refused(self):
        sys = cora.dynamics.NonlinearSys(lambda x: [cora.tensor.log(x[0])], 1)
        with self.assertRaises(cora.errors.OutOfDomain) as caught:
            sys.reach(box(0.5, 0.5), t_final=0.1, alg="linearization", time_step=0.01)
        self.assertIn("domain of log", str(caught.exception))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
