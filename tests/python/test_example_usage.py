"""test_example_usage - the usage snippet of the paper runs: examples/python/example_usage_01_intervals.py

The example is run as a program in an empty folder; it must exit cleanly and write the figure and
its TikZ export. The snippet is the one the CORA++ paper shows, so a change that breaks it fails here.
"""

# Authors:       Claude Sonnet 5.5
# Written:       10-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import subprocess
import sys
import tempfile
import unittest

import cora


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(cora.__file__)))


class ExampleUsage(unittest.TestCase):
    def test_the_intersection_of_two_intervals_is_an_interval(self):
        I1 = cora.sets.Interval([1, 2], [3, 4])
        I2 = cora.sets.Interval([2, 3], [4, 5])
        I3 = I1 & I2
        self.assertIsInstance(I3, cora.sets.Interval)
        self.assertEqual(I3.inf.tolist(), [2, 3])
        self.assertEqual(I3.sup.tolist(), [3, 4])

    def test_the_example_runs_and_writes_its_files(self):
        # the example is a program of its own: its folder is empty, the package is the one under test
        script = os.path.join(ROOT, "examples", "python", "example_usage_01_intervals.py")
        env = dict(os.environ, PYTHONPATH=PACKAGE_PARENT, MPLBACKEND="Agg")
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, script, "--save"], cwd=folder, env=env, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in ("intervals.png", "intervals.tikz"):
                self.assertTrue(os.path.getsize(os.path.join(folder, name)) > 0, name)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
