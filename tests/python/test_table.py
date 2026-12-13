"""test_table - cora.Table in Python: the streaming, the cells, the data and the default design

The tables are the library's (cora/global/table.h); these tests check the binding: the Python values
of the cells, the output on sys.stdout, the rows as data, and the switches.
"""

# Authors:       Claude Opus 5.5
# Written:       13-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Tobias Ladner
# CORA: global/functions/verbose/ascii/table/CORAtable.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import contextlib
import io
import json
import os
import tempfile
import unittest

import cora
import numpy as np


class Tables(unittest.TestCase):
    # a table streams on sys stdout
    def test_a_table_streams_on_sys_stdout(self):
        # the rows on sys.stdout as they come, then the same table as data
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            t = cora.Table("losses", ["epoch", "loss", "mean"], ["i", ".2f", "sum{%.1f & %.1f}"],
                           design="ascii")
            t.print_header()
            t.print_row([1, 0.5, [1.0, 3.0]])
            t.print_row([np.int64(2), None, np.array([2.0])])
            t.print_footer("done")
        text = out.getvalue()
        self.assertTrue(text.startswith("CORA table (losses):\n+-------+------+"))
        self.assertIn("|     1 | 0.50 | 2.0 ± 1.4 |", text)
        self.assertTrue(text.endswith("done\n"))
        self.assertEqual(t.rows[0][:2], [1, 0.5])
        self.assertIsNone(t.rows[1][1])
        self.assertEqual((t.title, t.headings, t.design), ("losses", ["epoch", "loss", "mean"], "ascii"))
        self.assertEqual(json.loads(t.json())["summary"], "done")
        self.assertIn("| epoch |", t.text())

    # a whole table and a file
    def test_a_whole_table_and_a_file(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cora.Table.print_table("all", ["n", "s"], [[1, "a"], [2, "b"]], design="csv")
        self.assertEqual(out.getvalue(), "n;s\n1;a\n2;b\n")
        with tempfile.TemporaryDirectory() as folder:
            name = os.path.join(folder, "t.md")
            t = cora.Table("file", ["a"], ["i"], design="markdown", file_name=name)
            t.print_header()
            t.print_row([3])
            t.print_footer()
            with open(name, encoding="utf-8") as f:
                self.assertEqual(f.read(), "| a |\n|---|\n| 3 |\n")

    # the default design and the switch
    def test_the_default_design_and_the_switch(self):
        self.addCleanup(cora.set_table_design, "cora")
        cora.set_table_design("minimalistic")
        self.assertEqual(cora.table_design(), "minimalistic")
        self.assertIn("json", cora._cora.table_designs())
        with self.assertRaises(ValueError):
            cora.set_table_design("fancy")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), cora.verbose("table", False):
            cora.Table("quiet", ["a"], ["i"]).print_header()
        self.assertEqual(out.getvalue(), "")

    # a list of parameters
    def test_a_list_of_parameters(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            p = cora.ParameterTable("Parameters", design="ascii")
            p.print_header()
            p.print_row("tol", "1e-6")
            p.print_row("inner", level=2)
        self.assertIn("|   - inner:", out.getvalue())
        self.assertIn("| - tol: 1e-6 ", p.text())


# the file also runs as a script, not only under ctest
if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
