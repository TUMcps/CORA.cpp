"""test_first_steps - what a first user meets: verdicts, inputs and messages

A result object is no verdict (bool raises and names the member to read), a truth value converts if
it is decided; verify takes one specification, an interval as its set and no input set; NaN and
complex numbers are refused where they enter; numpy's functions work on the symbols of a nonlinear
system, math's and branches name the way out.
"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: the Python package has no CORA counterpart.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import importlib.util
import math
import unittest
from unittest import mock

import cora
import numpy as np
from cora.dynamics import LinearSys, NonlinearSys
from cora.sets import Interval, Polytope, Zonotope
from cora.specification import FourValued, Kleene, Specification


class Verdicts(unittest.TestCase):
    def setUp(self):
        self.sys = LinearSys(-np.eye(2))
        self.problem = {"initial_set": Zonotope([1.0, 1.0], 0.1 * np.eye(2)), "t_final": 1.0}
        self.unsafe = Specification.unsafe_set(Polytope(np.array([[-1.0, 0.0]]), np.array([-0.5])))

    def test_a_result_is_no_truth_value(self):
        # "if sys.verify(...)" was true for a violated specification
        res = self.sys.verify(**self.problem, specs=[self.unsafe])
        self.assertFalse(res.verified)
        with self.assertRaisesRegex(ValueError, "r.verified"):
            bool(res)
        # a violation found, by its member and in the text
        found = self.sys.falsify([self.unsafe], **self.problem)
        self.assertTrue(found.falsified)
        with self.assertRaisesRegex(ValueError, "r.falsified"):
            bool(found)
        self.assertIn("falsified: r.run", repr(found))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "the ONNX reader needs torch")
    def test_a_verdict_on_a_network_is_no_truth_value(self):
        from cora.nn.verify import VerifyResult

        with self.assertRaisesRegex(ValueError, "unsat"):
            bool(VerifyResult("sat"))

    def test_a_missing_package_is_named(self):
        with mock.patch("importlib.util.find_spec", lambda name: None if name == "torch" else name):
            with self.assertRaisesRegex(ImportError, "pip install torch$"):
                cora.nn.verify_instance("net.onnx", "prop.vnnlib")

    def test_a_decided_truth_value_converts(self):
        # true and false convert, unknown and inconclusive do not
        for values in (Kleene, FourValued):
            self.assertIs(bool(values.true_), True)
            self.assertIs(bool(values.false_), False)
            with self.assertRaisesRegex(ValueError, "open"):
                bool(values.unknown)
        with self.assertRaisesRegex(ValueError, "open"):
            bool(FourValued.inconclusive)


class Inputs(unittest.TestCase):
    def test_verify_takes_the_simple_forms(self):
        # one specification, an interval, no input set: as the long form
        sys = LinearSys(np.array([[-1.0, -4.0], [4.0, -1.0]]), np.eye(2))
        X0 = Zonotope([1.0, 1.0], 0.1 * np.eye(2))
        for bound, verified in [(2.0, True), (1.05, False)]:
            box = Interval([-bound, -bound], [bound, bound])
            short = sys.verify(initial_set=X0, t_final=2.0, specs=Specification.safe_set(box))
            whole = sys.verify(initial_set=X0, t_final=2.0,
                               input_set=Zonotope([0.0, 0.0], np.zeros((0, 2))),
                               specs=[Specification.safe_set(Polytope(box))])
            self.assertEqual((short.verified, whole.verified), (verified, verified))
        # an open side of the interval restricts nothing
        half = Interval([-np.inf, -np.inf], [np.inf, 2.0])
        self.assertTrue(sys.verify(initial_set=X0, t_final=2.0,
                                   specs=Specification.safe_set(half)).verified)
        # another object is no specification
        with self.assertRaisesRegex(ValueError, "Specification or a list"):
            sys.verify(initial_set=X0, t_final=2.0, specs=box)

    def test_a_specification_and_the_runs_of_a_simulation(self):
        with self.assertRaisesRegex(ValueError, "safe_set"):
            Specification(Interval([0.0], [1.0]))
        sys = LinearSys(-np.eye(1))
        runs = sys.simulate_random(initial_set=Zonotope([1.0], [[0.1]]), t_final=0.1)
        self.assertEqual(np.asarray(runs.x).shape[0], 10)

    def test_nan_and_complex_numbers_are_refused(self):
        nan, eye = [float("nan"), 1.0], np.eye(2)
        for build in (lambda: Zonotope(nan, eye), lambda: Interval(nan, [2.0, 2.0]),
                      lambda: LinearSys(np.array([nan, nan]))):
            with self.assertRaisesRegex(ValueError, "NaN"):
                build()
        # numpy would drop the imaginary part
        with self.assertRaisesRegex(ValueError, "complex"):
            Zonotope(np.array([1j, 1.0]), eye)

    def test_the_symbols_of_a_nonlinear_system(self):
        start = {"initial_set": Zonotope([0.5, 0.0], 0.01 * np.eye(2)), "t_final": 0.2}

        def last(f):
            R = NonlinearSys(f, 2).reach(**start, time_step=0.05)
            return np.asarray(R.time_point[-1].center)

        by_numpy = last(lambda x: [x[1], -np.sin(x[0]) - np.sqrt(1 + x[1] ** 2)])
        by_cora = last(lambda x: [x[1], -cora.tensor.sin(x[0]) - cora.tensor.sqrt(1 + x[1] ** 2)])
        np.testing.assert_array_equal(by_numpy, by_cora)
        # a symbol is no number and decides no branch
        with self.assertRaisesRegex(ValueError, "cora.tensor"):
            NonlinearSys(lambda x: [math.sin(x[0]), x[1]], 2)
        with self.assertRaisesRegex(ValueError, "HybridAutomaton"):
            NonlinearSys(lambda x: [x[1] if x[0] > 0 else -x[1], x[0]], 2)


class Settings(unittest.TestCase):
    def test_every_setting_shows_its_value_and_how_to_change_it(self):
        with cora.checks(False), cora.linprog_check("on"):
            table = cora.settings()
        self.assertEqual((table["checks"].value, table["linprog_check"].value), (False, "on"))
        self.assertIn("cora.set_num_threads(n)", repr(table))
        # the functions and scopes that the table names exist
        for setting in table.values():
            for call in (setting.function, setting.scope):
                self.assertTrue(not call or callable(getattr(cora, call[5:].split("(")[0])), call)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
