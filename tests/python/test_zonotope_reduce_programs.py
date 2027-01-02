"""test_zonotope_reduce_programs - the reductions "constOpt" and "sadraddini" in Python

Both enclose the set with at most order * n generators.
"""

# Authors:       Claude Sonnet 5.6
# Written:       01-January-2027
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: contSet/@zonotope/reduce.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.sets import Zonotope


class Programs(unittest.TestCase):
    def test_hexagon(self):
        Z = Zonotope([1.0, -1.0], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        directions = np.random.default_rng(3).standard_normal((20, 2))
        reduced = [Z.reduce(method, 1) for method in ("constOpt", "sadraddini")]
        # the same by name
        for R in [*reduced, Z.reduce_const_opt(), Z.reduce_sadraddini()]:
            self.assertLessEqual(R.generators.shape[0], 2)
            for d in directions:
                self.assertGreaterEqual(R.support_function(d), Z.support_function(d) - 1e-9)

    def test_refused(self):
        Z = Zonotope([0.0, 0.0], [[1.0, 1.0], [2.0, 2.0], [0.5, 0.5]])
        with self.assertRaises(cora.errors.NotSupported):
            Z.reduce("constOpt", 1)
        with self.assertRaises(cora.errors.WrongValue):
            Z.reduce_sadraddini(0)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
