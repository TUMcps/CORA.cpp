"""test_make_dev_set - the sub-intervals and 2.0-only comparison of examples/vnncomp/make_dev_set.py
"""

# Authors:       Claude Opus 5.5
# Written:       29-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import importlib.util
import os
import re
import unittest

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_script():
    # the script by its path: it is no package
    path = os.path.join(ROOT, "examples", "vnncomp", "make_dev_set.py")
    spec = importlib.util.spec_from_file_location("make_dev_set_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SubBoxes(unittest.TestCase):
    def test_fixed_input_stays_fixed_and_box_shrinks(self):
        script = load_script()
        # one fixed input, one free input and an output assertion
        text = (
            "(assert (<= X_0 0.5))\n(assert (>= X_0 0.5))\n"
            "(assert (<= X_1 20.0))\n(assert (>= X_1 0.0))\n(assert (<= Y_0 0.5))\n"
        )
        out = script._resample_boxes(text, np.random.default_rng(0))
        bounds = {(op, i): float(v) for op, i, v in re.findall(r"\((<=|>=) X_(\d+) (\S+?)\)", out)}
        numbers = {f"X_{i}{op}": v for (op, i), v in bounds.items()}
        # the fixed input stays, the free one lies inside its interval
        self.assertEqual(numbers["X_0<="], 0.5)
        self.assertEqual(numbers["X_0>="], 0.5)
        self.assertGreaterEqual(numbers["X_1>="], 0.0)
        self.assertLessEqual(numbers["X_1<="], 20.0)
        self.assertLess(numbers["X_1>="], numbers["X_1<="])
        self.assertTrue(out.rstrip().endswith("(assert (<= Y_0 0.5))"))


class Only20Comparison(unittest.TestCase):
    def test_same_numbers_up_to_rounding_noise(self):
        script = load_script()
        a = script._numbers("; comment 9.9\n(assert (>= X1[0,1] 0.123456789))\n")
        b = script._numbers("(assert (>= X1[0,1] 0.123456781))\n")
        c = script._numbers("(assert (>= X1[0,1] 0.2))\n")
        # rounding noise passes, another value or another length does not
        self.assertTrue(script._close(a, b))
        self.assertFalse(script._close(a, c))
        self.assertFalse(script._close(a, script._numbers("(assert (>= X1[0,1] 0.1))(assert 1)")))

    def test_smart_turn_is_2_0_only(self):
        script = load_script()
        self.assertIn("smart_turn_multimodal_2026", script.ONLY_2_0)
        self.assertNotIn("yolo_2023", script.ONLY_2_0)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
