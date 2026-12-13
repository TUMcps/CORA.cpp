"""test_banner - the two "CORA info (example):" blocks of the Python examples
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       29-September-2026
# Last update:   13-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import subprocess
import sys
import tempfile
import unittest

import cora


class Banner(unittest.TestCase):
    # the opening block names the example, version, backend and threads; the closing one the time
    def test_an_example_prints_header_and_footer(self):
        out = run("example_banner_check.py", "print('body')").stdout
        start = (f"CORA info (example):\n\u2570 example_banner_check.py \u00b7 CORA++ {cora.version()}"
                 f" \u00b7 backend {cora.current_backend()} \u00b7 ")
        self.assertTrue(out.startswith(start), out)
        self.assertIn("body", out)
        self.assertIn("example_banner_check.py done in ", out)
        self.assertLess(out.index("body"), out.index("done in"))

    def test_the_banner_can_be_switched_off(self):
        out = run("example_banner_check.py", "print('body')", CORA_VERBOSE="banner=0").stdout
        self.assertEqual(out, "body\n")

    def test_another_script_prints_nothing(self):
        self.assertEqual(run("analysis.py", "print('only this')").stdout, "only this\n")

    def test_an_example_that_fails_prints_no_footer(self):
        result = run("example_banner_fails.py", "raise RuntimeError('broken on purpose')")
        self.assertIn("CORA info (example):", result.stdout)
        self.assertNotIn("done in", result.stdout)
        self.assertIn("broken on purpose", result.stderr)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(cora.__file__)))


def run(name, code, **env_vars):
    """Runs a script called `name` that imports cora and then executes `code`; returns the result."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write("import cora\n" + code + "\n")
        env = dict(os.environ, PYTHONPATH=PACKAGE_PARENT, PYTHONIOENCODING="utf-8", **env_vars)
        return subprocess.run([sys.executable, path], capture_output=True, text=True, env=env)


# the file also runs as a script, not only under ctest
if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
