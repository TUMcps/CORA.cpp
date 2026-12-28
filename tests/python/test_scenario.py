"""test_scenario - CommonRoad and CommonOcean files (cora.dynamics.commonroad2cora)
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: converter/commonroad2cora/commonroad2cora.m
# CORA: converter/commonocean2cora/commonocean2cora.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import tempfile
import unittest

import cora
import numpy as np
from cora.dynamics import commonocean2cora, commonroad2cora


# a car of 4 m x 2 m at (x, 0), then at (x + 3, 0)
CAR = """<?xml version="1.0"?>
<{root} {root}Version="{version}" timeStepSize="0.5">
<dynamicObstacle><shape><rectangle><length>4</length><width>2</width></rectangle></shape>
<initialState><position><point><x>{x}</x><y>0</y></point></position>
<orientation><exact>0</exact></orientation></initialState>
<trajectory><state><position><point><x>{y}</x><y>0</y></point></position>
<orientation><exact>0</exact></orientation><time><exact>2</exact></time></state></trajectory>
</dynamicObstacle></{root}>
"""


# both formats read the same car; the second place is 3 m on
class Scenarios(unittest.TestCase):
    def test_readers(self):
        self.enterContext(cora.backend("eigen"))
        rng = np.random.default_rng(5)
        readers = ((commonroad2cora, "commonRoad", "2020a"),
                   (commonocean2cora, "commonOcean", "2022a"))
        with tempfile.TemporaryDirectory() as folder:
            for read, root, version in readers:
                x = float(rng.uniform(-9, 9))
                path = os.path.join(folder, root + ".xml")
                with open(path, "w") as file:
                    file.write(CAR.format(root=root, version=version, x=x, y=x + 3))
                # the two places of the car
                s = read(path)
                self.assertEqual(len(s.dynamic_obstacles), 2)
                last = s.dynamic_obstacles[1]
                self.assertAlmostEqual(last.set.volume(), 8.0)
                np.testing.assert_allclose(last.time.inf, [1.0])
                np.testing.assert_allclose(last.set.interval().inf, [x + 1, -1])
                self.assertIsNone(s.initial_state)
                self.assertIn("2 dynamic", s.display())
        with self.assertRaises(cora.CORAError):
            commonroad2cora("no_such_file.xml")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
