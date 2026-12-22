"""test_terminal - CORA's messages in Python: infos through logging, the switches, JSON output

The texts are the library's; these tests check how Python receives them: the logger of the call,
the verbose switches by function object and kind, the `with` scope, set_output and the help note
of an error.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.6
# Written:       13-December-2026
# Last update:   22-December-2026
# Reviewed:      ---

# CORA.cpp only: the Python package has no CORA counterpart.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import contextlib
import io
import json
import logging
import os
import sys
import unittest
from unittest import mock

import cora
import numpy as np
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
        self.assertEqual((record["kind"], record["id"], record["text"]), ("info", "example", "example_a.py"))
        with self.assertRaises(ValueError):
            cora.set_output("yaml")

    # the help note of an error
    def test_the_help_note_of_an_error(self):
        error = cora.errors.WrongValue("LinearSys.reach: x")
        error.help = ("LinearSys.reach", "alg", "standard")
        cora._terminal._noted(error)
        self.assertEqual(getattr(error, "__notes__", None),
                         ['help: cora.help("LinearSys.reach", "alg", "standard")'])

    # a duration in running text, its seconds kept in the record
    def test_a_duration_in_the_best_unit(self):
        with mock.patch.object(sys, "stdout", _Stream()):
            shown = [cora.format_duration(s) for s in (0.00042, 0.83, 3.14, 59.96, 7500.0, -1.0)]
        self.assertEqual(shown, ["420 \u00b5s", "830 ms", "3.1 s", "1 min 0 s", "2 h 05 min", "\u2013"])
        cora.set_output("json")
        self.addCleanup(cora.set_output, "text")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cora._cora._print_info("example", "done in 1 min 12 s", "info", 72.0)
        self.assertEqual(json.loads(out.getvalue())["time_s"], 72.0)

    # the record as json
    def test_the_record_as_json(self):
        record = json.loads(cora._cora._json("warning", "approximation", "Zonotope.mink_diff", "", "t", []))
        self.assertTrue(record["description"])


# the file also runs as a script, not only under ctest
if __name__ == "__main__":
    unittest.main()


class _Stream(io.StringIO):
    """A stream of UTF-8 that may claim to be a terminal."""

    def __init__(self, tty=False):
        super().__init__()
        self.tty = tty

    @property
    def encoding(self):
        return "utf-8"

    def isatty(self):
        return self.tty


class Encodings(unittest.TestCase):
    def test_a_stream_without_an_encoding_holds_unicode(self):
        # a StringIO, whatever the locale or the console say
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"LC_ALL": "C"}), contextlib.redirect_stdout(out):
            cora._cora._print_info("example", "example_a.py")
        self.assertEqual(out.getvalue(), "CORA info (example):\n╰ example_a.py\n")


def _sum_of_different_dimensions():
    """Raises the DimensionMismatch of ContSet.plus from this file's frame."""
    return cora.sets.Zonotope(np.zeros(2), np.eye(2)) + cora.sets.Zonotope(np.zeros(3), np.eye(3))


class ExceptHook(unittest.TestCase):
    # an uncaught CORAError is its block with the user's frames, any other error Python's
    def setUp(self):
        clean = {
            k: v
            for k, v in os.environ.items()
            if k not in ("NO_COLOR", "FORCE_COLOR", "CORA_OUTPUT", "CORA_TRACEBACK", "TERM")
        }
        self.enterContext(mock.patch.dict(os.environ, clean, clear=True))
        self.addCleanup(cora.set_output, "text")

    def shown(self, tty=False, raiser=_sum_of_different_dimensions):
        """What sys.excepthook writes on a stderr of UTF-8 for the error `raiser` raises."""
        try:
            raiser()
        except Exception as caught:  # noqa: BLE001  any error, as the hook gets it
            error = caught
        err = _Stream(tty)
        with mock.patch.object(sys, "stderr", err):
            sys.excepthook(type(error), error, error.__traceback__)
        return err.getvalue()

    # plain: the error first, then the frames of this file, none of the package
    def test_plain_the_error_first_then_the_users_frames(self):
        text = self.shown()
        lines = text.splitlines()
        self.assertEqual(lines[0], "CORA error (dimensionMismatch):  cora.errors.DimensionMismatch")
        self.assertEqual(lines[1], "\u2502 ContSet.plus: the sets differ in dimension, "
                                   "Zonotope of 2 and Zonotope of 3")
        self.assertEqual(lines[2], '\u2502 help: cora.help("ContSet.plus")')
        self.assertEqual(lines[3:5], ["\u2502", "\u2502 Traceback (most recent call last):"])
        self.assertTrue(lines[-1].startswith("\u2570 "))
        self.assertIn("test_terminal.py", text)
        self.assertNotIn(os.sep + "cora" + os.sep + "__init__", text)
        self.assertNotIn("\x1b[", text)
        self.assertNotIn("\u2502 \n", text)

    # every frame with CORA_TRACEBACK=full: also those of the package
    def test_every_frame_with_cora_traceback_full(self):
        def unknown_name():
            cora.help("no_such_name_of_the_library")

        self.assertNotIn("_help.py", self.shown(raiser=unknown_name))
        os.environ["CORA_TRACEBACK"] = "full"
        self.assertIn("_help.py", self.shown(raiser=unknown_name))

    # coloured on a terminal: the header in the colour of errors, the frames dimmed
    def test_coloured_on_a_terminal(self):
        text = self.shown(tty=True)
        self.assertTrue(text.startswith("\x1b["), repr(text[:20]))
        # the frames in the muted grey, in whatever colours the terminal has
        self.assertRegex(text, r"\x1b\[(38;2;107;114;128|38;5;243|90)m  File ")

    # json: the record alone
    def test_json_the_record(self):
        cora.set_output("json")
        record = json.loads(self.shown())
        self.assertEqual((record["kind"], record["id"], record["call"]),
                         ("error", "dimensionMismatch", "ContSet.plus"))

    # another error goes to the hook before
    def test_another_error_passes_through(self):
        previous = mock.Mock()
        hook = cora._terminal._chained(previous)
        error = KeyError("k")
        hook(KeyError, error, None)
        previous.assert_called_once_with(KeyError, error, None)

    # a chained error in Python's form, then the block
    def test_a_chained_error_first(self):
        def chained():
            try:
                raise KeyError("first")
            except KeyError:
                _sum_of_different_dimensions()

        text = self.shown(raiser=chained)
        self.assertLess(text.index("KeyError: 'first'"), text.index("CORA error (dimensionMismatch):"))

    # an error without a frame of the user's: no traceback part
    def test_no_traceback_without_frames_of_the_user(self):
        error = cora.errors.WrongValue("x")
        error.id, error.call, error.inner_call, error.text, error.help = ("wrongValue", "", "", "x", None)
        self.assertNotIn("Traceback", cora._terminal._traceback_text(type(error), error, None))


class Records(unittest.TestCase):
    # the pointers of help run as they are pasted; no page is None
    def test_help_runs_as_pasted_and_is_none_without_a_page(self):
        with self.assertRaises(cora.errors.DimensionMismatch) as caught:
            _sum_of_different_dimensions()
        self.assertEqual(caught.exception.help, ("ContSet.plus",))
        with contextlib.redirect_stdout(io.StringIO()):
            cora.help(*caught.exception.help)
        with self.assertRaises(cora.errors.WrongValue) as caught:
            cora.help("no_such_name_of_the_library")
        self.assertIsNone(caught.exception.help)

    # an unknown keyword of an algorithm names alg.<name> and has its help line
    def test_an_unknown_keyword_names_the_algorithm(self):
        from cora.dynamics import alg

        with self.assertRaises(cora.errors.RedundantNameValuePair) as caught:
            alg.Standard(time_stepp=0.01)
        self.assertEqual(str(caught.exception),
                         "alg.Standard: unknown keyword 'time_stepp'; did you mean 'time_step'?")
        self.assertEqual(caught.exception.help, ("alg.Standard",))


# ----------------------------------------  END OF CODE  ----------------------------------------- #
