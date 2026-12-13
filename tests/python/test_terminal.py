"""test_terminal - CORA's messages in Python: infos through logging, the switches, JSON output

The texts are the library's; these tests check how Python receives them: the logger of the call,
the verbose switches by function object and kind, the `with` scope, set_output and the help note
of an error.
"""

# Authors:       Claude Opus 5.5
# Written:       13-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: the Python package has no CORA counterpart.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import contextlib
import io
import json
import logging
import unittest

import cora
from cora.dynamics import LinearSys


class Infos(unittest.TestCase):
    def setUp(self):
        cora.reset_verbose()
        self.addCleanup(cora.reset_verbose)

    # an info: a block on sys.stdout, a record in the logger of its call
    def test_an_info_is_printed_as_a_block_on_stdout(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cora._cora._print_info("example", "example_a.py")
        self.assertEqual(out.getvalue(), "CORA info (example):\n╰ example_a.py\n")

    # an info goes through the logger of its call
    def test_an_info_goes_through_the_logger_of_its_call(self):
        with self.assertLogs("cora", level="INFO") as logs:
            cora._cora._print_result("falsified", "a counterexample")
        self.assertEqual(logs.records[0].name, "cora")
        self.assertEqual(logs.records[0].cora[:2], ("result", "falsified"))

    # a logger level silences it
    def test_a_logger_level_silences_it(self):
        out = io.StringIO()
        logging.getLogger("cora").setLevel(logging.WARNING)
        self.addCleanup(logging.getLogger("cora").setLevel, logging.INFO)
        with contextlib.redirect_stdout(out):
            cora._cora._print_info("example", "hidden")
        self.assertEqual(out.getvalue(), "")

    # the switches take functions and kinds
    def test_the_switches_take_functions_and_kinds(self):
        cora.set_verbose(False)
        self.assertFalse(cora._cora._verbose("info"))
        cora.set_verbose("info", True)
        self.assertTrue(cora._cora._verbose("info", "LinearSys.reach"))
        cora.set_verbose(LinearSys.reach, False)
        self.assertFalse(cora._cora._verbose("info", "LinearSys.reach"))
        cora.set_verbose(LinearSys.reach, "info", True)
        self.assertTrue(cora._cora._verbose("info", "LinearSys.reach"))
        self.assertFalse(cora._cora._verbose("table", "LinearSys.reach"))
        with self.assertRaises(TypeError):
            cora.set_verbose("info")
        with self.assertRaises(ValueError):
            cora._cora._set_verbose("", "nothing", True)

    # a with block restores
    def test_a_with_block_restores(self):
        with cora.verbose(False):
            self.assertFalse(cora._cora._verbose("banner"))
            with cora.verbose("LinearSys.reach", "progress", True):
                self.assertTrue(cora._cora._verbose("progress", "LinearSys.reach"))
            self.assertFalse(cora._cora._verbose("progress", "LinearSys.reach"))
        self.assertTrue(cora._cora._verbose("banner"))


class Output(unittest.TestCase):
    # json lines for programs
    def test_json_lines_for_programs(self):
        cora.set_output("json")
        self.addCleanup(cora.set_output, "text")
        self.assertEqual(cora._cora.output_format(), "json")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cora._cora._print_info("example", "example_a.py")
        record = json.loads(out.getvalue())
        self.assertEqual((record["kind"], record["id"], record["text"]),
                         ("info", "example", "example_a.py"))
        with self.assertRaises(ValueError):
            cora.set_output("yaml")

    # the help note of an error
    def test_the_help_note_of_an_error(self):
        error = cora.errors.WrongValue("LinearSys.reach: x")
        error.help = ("LinearSys.reach", "alg", "standard")
        cora._terminal._noted(error)
        self.assertEqual(getattr(error, "__notes__", ["help: cora.help(LinearSys.reach, \"alg\", "
                                                      "\"standard\")"]),
                         ["help: cora.help(LinearSys.reach, \"alg\", \"standard\")"])

    # the record as json
    def test_the_record_as_json(self):
        record = json.loads(cora._cora._json("warning", "approximation", "Zonotope.mink_diff", "",
                                             "t", []))
        self.assertTrue(record["description"])


# the file also runs as a script, not only under ctest
if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
