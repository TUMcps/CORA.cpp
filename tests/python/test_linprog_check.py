"""test_linprog_check - cora.linprog_check, set_default_linprog_check and linprog_checked.

The values are those of the C++ test, tests/global/test_linprog_check.cpp.
"""

# Authors:       Claude Sonnet 5.6
# Written:       22-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import subprocess
import sys
import threading
import unittest

import cora
import numpy as np


class LinProgCheckTest(unittest.TestCase):
    def tearDown(self):
        cora.set_default_linprog_check("auto")

    def test_auto_checks_on_lean_only(self):
        for backend in ("eigen", "lean"):
            with cora.backend(backend):
                self.assertEqual(cora.current_linprog_check(), "auto")
                self.assertEqual(cora.linprog_checked(), backend == "lean")
                with cora.linprog_check("on"):
                    self.assertTrue(cora.linprog_checked())
                    with cora.linprog_check("off"):
                        self.assertFalse(cora.linprog_checked())
                    self.assertEqual(cora.current_linprog_check(), "on")

    # nesting and restoring
    def test_scopes_are_restored_after_an_exception(self):
        with cora.linprog_check("off"):
            with self.assertRaises(RuntimeError), cora.linprog_check("on"):
                raise RuntimeError("out of the scope")
            self.assertEqual(cora.current_linprog_check(), "off")
        self.assertEqual(cora.current_linprog_check(), "auto")

    def test_unknown_names_are_refused(self):
        with self.assertRaises(ValueError), cora.linprog_check("maybe"):
            pass
        with self.assertRaises(ValueError):
            cora.set_default_linprog_check("maybe")
        self.assertEqual(cora.current_linprog_check(), "auto")

    def test_the_default_reaches_new_threads_a_scope_does_not(self):
        seen = []
        cora.set_default_linprog_check("on")
        with cora.linprog_check("off"):
            thread = threading.Thread(target=lambda: seen.append(cora.current_linprog_check()))
            thread.start()
            thread.join()
        self.assertEqual(seen, ["on"])

    # one program whose checked and unchecked bounds differ
    def test_checked_and_unchecked_bounds_differ(self):
        third = 1.0 / 3.0  # below 1/3
        A = np.array([[3.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        b = np.array([1.0, 0.0, 1.0, 0.0])
        for backend in ("eigen", "lean"):
            with cora.backend(backend):
                P = cora.sets.Polytope(A, b)
                with cora.linprog_check("on"):
                    checked = np.asarray(P.interval().sup)[0]
                with cora.linprog_check("off"):
                    unchecked = np.asarray(P.interval().sup)[0]
            self.assertEqual(checked, np.nextafter(third, 1.0))  # the proved bound
            self.assertEqual(unchecked, third)  # the solver's optimum

    def test_environment_sets_the_default(self):
        code = "import cora; print(cora.current_linprog_check())"
        for value, expected in (("on", "on"), ("off", "off"), ("maybe", "auto")):
            env = dict(os.environ, CORACPP_LINPROG_CHECK=value)
            out = subprocess.run(
                [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
            )
            self.assertEqual(out.stdout.split()[-1], expected)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
