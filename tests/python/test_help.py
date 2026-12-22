"""test_help - cora.help and cora.choices: the pages and tables with Python's calls

An own algorithm in them, the forms of the names, the errors and the commands of the README.
"""

# Authors:       Claude Opus 5.5
# Written:       09-December-2026
# Last update:   13-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import contextlib
import io
import os
import re
import unittest

import cora
import numpy as np
from cora.dynamics import LinearSys
from cora.sets import Zonotope


def printed(*args):
    """What cora.help prints for the arguments."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cora.help(*args)
    return out.getvalue()


class Objects(unittest.TestCase):
    def test_help_and_choices_say_how_to_use_them(self):
        self.assertIn('cora.help("Zonotope")', repr(cora.help))
        self.assertIn('cora.help("LinearSys.reach", "alg")', repr(cora.help))
        self.assertIn("returns", repr(cora.choices))
        self.assertIn("Syntax", cora.help.__doc__)

    def test_they_are_not_exported_by_star(self):
        names = {}
        exec("from cora import *", names)
        self.assertNotIn("help", names)
        self.assertNotIn("choices", names)
        self.assertIn("version", names)


# The tables of an argument ------------------------------------------------------------------------

class Tables(unittest.TestCase):
    def test_the_choices_of_alg(self):
        text = printed(LinearSys.reach, "alg")
        self.assertTrue(text.startswith("CORA table (LinearSys.reach: alg):\n"))
        for header in ("Name", "Description", "Options", "Registered in"):
            self.assertIn(header, text)
        self.assertIn("standard (default)", text)
        self.assertIn('cora.help("LinearSys.reach", "alg", "<name>") for one of them.', text)
        self.assertEqual(text, printed("LinearSys.reach", "alg"))
        self.assertEqual(text, printed("cora.dynamics.LinearSys.reach", "alg"))

    def test_choices_returns_the_table(self):
        table = cora.choices(LinearSys.reach, "alg")
        self.assertIn("krylov", table.names())
        self.assertTrue(table["standard"].is_default)
        self.assertEqual(table["standard"].source, "built-in")
        self.assertIn("time_step", [o["name"] for o in table["standard"].options])
        self.assertIn("<table>", table._repr_html_())
        self.assertEqual(len(cora.choices(LinearSys.reach)), len(table))  # its one argument
        with self.assertRaisesRegex(cora.errors.WrongValue, 'did you mean "krylov"'):
            table["krylv"]

    def test_one_entry_with_its_options(self):
        text = printed(LinearSys.reach, "alg", "standard")
        for header in ("Option", "Type", "Default", "Allowed", "Description"):
            self.assertIn(header, text)
        self.assertIn('alg="standard"', text)

    def test_the_backends(self):
        table = cora.choices(cora.backend)
        self.assertTrue(table["eigen"].is_default)
        self.assertIn("lean", table.names())

    def test_the_backends_say_that_lean_is_the_certified_one(self):
        self.assertIn("certified reference", printed("cora.backend", "spec", "lean"))
        for name in ("eigen", "torch"):
            if name in cora.choices(cora.backend).names():
                self.assertIn("not certified", printed("cora.backend", "spec", name))
        self.assertIn('Certificates come with\n"lean" only', printed("cora.backend"))


# The pages ----------------------------------------------------------------------------------------

class Pages(unittest.TestCase):
    def test_a_function_shows_its_block_without_the_semicolons(self):
        # the block of the file as written, the ; of its Syntax lines dropped
        text = printed(Zonotope.reduce)
        self.assertIn("Syntax:", text)
        self.assertIn("Zred = Z.reduce()\n", text)
        self.assertEqual(text, printed("Zonotope.reduce"))
        Z = Zonotope(np.zeros(2), np.eye(2))
        self.assertEqual(text, printed(Z.reduce))

    def test_the_syntax_is_written_in_python(self):
        # a typed declaration, a designated initializer and name-value pairs in Python's form
        text = printed(LinearSys.reach)
        self.assertIn("R = sys.reach(problem, alg.Standard(time_step=0.01))\n", text)
        self.assertIn('R = sys.reach(problem, "standard", {"time_step": 0.01})\n', text)
        self.assertNotIn("ReachSet<>", text)
        self.assertNotIn("\x1b[", text)  # plain, as printed into a pipe

    # an instance names its class; a group counts own and inherited members
    def test_a_class_with_its_groups(self):
        Z = Zonotope(np.zeros(2), np.eye(2))
        self.assertEqual(printed(Zonotope), printed(Z))
        methods = printed(Zonotope, "methods")
        self.assertTrue(methods.startswith("CORA table (Zonotope: methods ("))
        self.assertIn("inherited from ContSet)", methods)
        self.assertIn('cora.help("Zonotope.<name>") for one of them.', methods)
        self.assertIn("reduce", cora.choices(Zonotope, "methods").names())

    def test_a_bare_method_name_of_several_classes(self):
        text = printed("reduce")
        self.assertTrue(text.startswith('"reduce" is a method of several classes:'))
        self.assertIn("Zonotope.reduce", text)

    # cora.sets and sets are the same page; the overview starts with the version
    def test_namespaces_topics_and_the_overview(self):
        self.assertEqual(printed("cora.sets"), printed("sets"))
        self.assertIn("Zonotope - ", printed("sets"))
        self.assertIn("@cora.dynamics.register_algorithm", printed("register"))
        overview = printed()
        self.assertTrue(overview.startswith("CORA++ " + cora.version() + ":"))
        for part in ("Sets (cora.sets)", "Dynamics (cora.dynamics)", "Can be registered", "Next:"):
            self.assertIn(part, overview)

    def test_the_spellings_of_matlab_and_cpp(self):
        # each other spelling: the canonical page under one line naming both
        canonical = printed("Zonotope.reduce")
        line = "(MATLAB: zonotope/reduce; CORA++: Zonotope.reduce)\n"
        for spelled in ("zonotope/reduce", "Zonotope::reduce", "zonotope.reduce",
                        "cora::sets::Zonotope::reduce"):
            self.assertEqual(printed(spelled), line + canonical, spelled)
        self.assertEqual(printed("sets.Zonotope.reduce"), canonical)
        self.assertEqual(printed("cora.sets.Zonotope.reduce"), canonical)
        with self.assertRaisesRegex(cora.errors.WrongValue, "did you mean"):
            cora.help("zonotpe/reduce")
        # choices keep the canonical spelling only
        with self.assertRaises(cora.errors.WrongValue):
            cora.choices("linearsys.reach", "alg")

    def test_unknown_names_and_groups(self):
        with self.assertRaisesRegex(cora.errors.WrongValue,
                                    '"method" is no group of Zonotope; did you mean "methods"'):
            cora.help(Zonotope, "method")
        with self.assertRaisesRegex(cora.errors.WrongValue, 'did you mean "Zonotope"'):
            cora.help("Zonotpe")
        with self.assertRaisesRegex(cora.errors.WrongValue, 'did you mean "register"'):
            cora.help("registr")


# An own algorithm and the README ------------------------------------------------------------------

class OwnAlgorithm(unittest.TestCase):
    def test_an_own_algorithm_is_listed_and_runs(self):
        @cora.dynamics.register_algorithm(LinearSys.reach, "help_euler", replace=True)
        def help_euler(sys, problem, time_step: float = 0.1):
            """Euler steps of the test."""
            return cora.dynamics.ReachSet(time_interval=[problem.initial_set],
                                          time_point=[problem.initial_set])

        # listed with its docstring, file, options and call
        entry = cora.choices(LinearSys.reach, "alg")["help_euler"]
        self.assertEqual(entry.description, "Euler steps of the test.")
        self.assertTrue(entry.source.startswith("test_help.py:"))
        self.assertEqual([o["name"] for o in entry.options], ["time_step"])
        self.assertIn('alg="help_euler"', printed(LinearSys.reach, "alg", "help_euler"))
        # run by its name; a built-in name is never replaced
        sys = LinearSys(np.array([[-1.0]]))
        X0 = Zonotope(np.array([1.0]), np.array([[0.1]]))
        sys.reach(cora.dynamics.ReachProblem(initial_set=X0, t_final=1.0), help_euler(time_step=0.5))
        with self.assertRaisesRegex(cora.errors.WrongValue, "built in"):
            cora.dynamics.register_algorithm(LinearSys.reach, "standard", replace=True)(help_euler.function)


class Readme(unittest.TestCase):
    def test_the_commands_of_the_readme_run(self):
        with open(os.path.join(os.path.dirname(__file__), "..", "..", "README.md")) as f:
            readme = f.read()
        commands = re.findall(r"`(cora\.help\([^`]*\))`", readme)
        self.assertGreaterEqual(len(commands), 2)
        for command in commands:
            with contextlib.redirect_stdout(io.StringIO()):
                eval(command, {"cora": cora, "LinearSys": LinearSys})


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
