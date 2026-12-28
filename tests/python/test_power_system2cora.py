"""test_power_system2cora - load_power_system_case and power_system2cora in Python.

The bindings forward: a two-bus case file gives the admittance matrix of its line and the system
with the balances of a grid without losses at rest; the fields of a grid can be set.
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: converter/powerSystem2cora/loadPowerSystemCase.m
# CORA: converter/powerSystem2cora/powerSystem2cora.m
# CORA: converter/powerSystem2cora/private/priv_reorderBuses.m
# CORA: converter/powerSystem2cora/private/priv_symPowerVariables.m
# CORA: converter/powerSystem2cora/private/priv_generateConstraintEquations.m
# CORA: converter/powerSystem2cora/private/priv_generateDynamicEquations.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import tempfile
import unittest

import cora
import numpy as np


CASE = """mpc.baseMVA = 100;
mpc.bus = [1 3 0 0 0 0 1 1 0; 2 1 50 0 0 0 1 1 0];
mpc.branch = [1 2 0 0.1 0 0 0 0 0 0 1];
"""


class PowerSystem(unittest.TestCase):
    def test_two_buses(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "case2.m")
            with open(path, "w") as f:
                f.write(CASE)
            grid = cora.dynamics.load_power_system_case(path)
        self.assertEqual(grid.name, "case2")
        self.assertTrue(np.allclose(grid.G, 0))
        self.assertTrue(np.allclose(grid.B, [[-10, 10], [10, -10]]))
        sys = cora.dynamics.power_system2cora(grid)
        self.assertEqual((sys.dim, sys.input_dim, sys.constraint_dim), (3, 3, 3))
        # equal voltages and angles: the line carries nothing, the generator its reactive 0
        x = np.array([0.0, 120 * np.pi, 0.0])
        y = np.array([1.0, 1.0, 0.0])
        g = sys.constraints(x, y, np.zeros(3))
        self.assertTrue(np.allclose(g, [0.0, 0.5, 0.0]))
        grid.Pd = [0.0, 0.0]
        g = cora.dynamics.power_system2cora(grid).constraints(x, y, np.zeros(3))
        self.assertTrue(np.allclose(g, 0.0))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
