"""test_run_example - scripts/run_example.py, the F5 of VS Code, runs Python and C++ examples

The examples are built in ctest's build directory, whose settings scripts/build.sh keeps; without
one (unittest run by hand) the tests that build are skipped rather than configure a new tree.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       29-September-2026
# Last update:   18-November-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import subprocess
import sys
import tempfile
import unittest


# the build directory the examples are built in: ctest names its own; without one, nothing is built
BUILD = os.environ.get("CORACPP_BUILD", "")

CONFIGURED = bool(BUILD) and os.path.isfile(os.path.join(BUILD, "CMakeCache.txt"))


@unittest.skipIf(sys.platform == "win32", "the helper scripts of the repository need bash")
class RunExample(unittest.TestCase):
    @unittest.skipUnless(CONFIGURED, "no configured CORACPP_BUILD to build the examples in")
    def test_a_python_example_runs_with_its_blocks(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "example_run_check.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write("import cora\nprint('example body')\n")
            result = run(path)
        # the block markers and the header frame the output of the example
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CORA info (example):", result.stdout)
        self.assertIn("example_run_check.py \u00b7 CORA++ ", result.stdout)
        self.assertIn("example body", result.stdout)
        self.assertIn("example_run_check.py done in ", result.stdout)

    @unittest.skipUnless(CONFIGURED, "no configured CORACPP_BUILD to build the examples in")
    def test_a_failing_python_example_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "example_run_fails.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write("import cora\nraise RuntimeError('broken on purpose')\n")
            result = run(path)
        self.assertNotEqual(result.returncode, 0)
        # a failing example is described
        self.assertIn("broken on purpose", result.stderr)

    def test_something_that_is_no_example_is_described(self):
        result = run(os.path.join(ROOT, "README.md"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("neither a .py nor a .cpp example", result.stderr)

    @unittest.skipUnless(CONFIGURED, "no configured CORACPP_BUILD to build the examples in")
    def test_a_cpp_example_is_built_and_run(self):
        result = run(os.path.join(ROOT, "examples", "cpp", "example_linear_reach_03_specification.cpp"))
        self.assertEqual(result.returncode, 0, result.stderr)
        header = "example_linear_reach_03_specification.cpp \u00b7 CORA++ "
        self.assertIn(header, result.stdout)
        self.assertIn("example_linear_reach_03_specification.cpp done in ", result.stdout)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

SCRIPT = os.path.join(ROOT, "scripts", "run_example.py")


def run(path):
    """Runs the script on the file `path` and returns the finished process."""
    return subprocess.run([sys.executable, SCRIPT, path], capture_output=True, text=True, cwd=ROOT)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
