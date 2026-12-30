"""test_readme - the programs of README.md's quickstart and of docs/adding_a_set.md run as they stand

The Python program runs and prints what its comment says; the one on ONNX files names a function
that exists, with these arguments. The C++ program is built by the ctest install/consumer.
"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: the README of this repository.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import contextlib
import inspect
import io
import re
import unittest
from pathlib import Path

import cora


README = Path(__file__).resolve().parents[2] / "README.md"


def programs(language):
    """The code blocks of the quickstart in a language."""
    text = README.read_text(encoding="utf-8")
    section = text.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
    return re.findall(rf"```{language}\n(.*?)```", section, re.S)


class Quickstart(unittest.TestCase):
    def test_the_first_program_runs(self):
        # without a window: the plot goes to a file format
        try:
            import matplotlib
        except ImportError:
            self.skipTest("the program plots with matplotlib")
        matplotlib.use("Agg")
        # it prints the verdict
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(programs("python")[0], "README.md", "exec"), {})
        self.assertEqual(out.getvalue().strip(), "True")

    def test_the_set_of_the_page_on_own_sets(self):
        page = (README.parent / "docs" / "adding_a_set.md").read_text(encoding="utf-8")
        # the blocks follow each other: the class, its use, the sum with a zonotope
        found = {}
        for block in re.findall(r"```python\n(.*?)```", page, re.S):
            exec(compile(block, "adding_a_set.md", "exec"), found)
        self.assertAlmostEqual(found["B"].support_function([1.0, 0.0]), 1.5)
        self.assertAlmostEqual(found["S"].support_function([1.0, 0.0]), 2.5)
        self.assertAlmostEqual(found["B"].center[1], 2.0)

    def test_the_network_program_calls_what_exists(self):
        self.assertIn("cora.nn.verify_instance(", programs("python")[1])
        inspect.signature(cora.nn.verify_instance).bind("a.onnx", "b.vnnlib", timeout=60)

    def test_the_c_plus_plus_program_stands_there(self):
        self.assertIn("int main()", programs("cpp")[0])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
