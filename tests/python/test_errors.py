"""test_errors - the error classes of cora.errors, and the messages of errors and warnings

A message starts with the call of the user, "Zonotope.contains: ..."; a warning is a
cora.CORAWarning of the subclass of its kind whose text starts so too, with the function that
warned inside as a hint. Both carry the record (id, call, inner_call, text, help).
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       08-December-2026
# Last update:   13-December-2026
# Reviewed:      ---

# CORA.cpp only: the message in Python names the identifier by its class (#492)

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest
import warnings

import cora
import numpy as np
from cora.dynamics import LinearSys, ReachProblem, ReachSet, register_algorithm


class Errors(unittest.TestCase):
    # the message has no identifier prefix
    def test_the_message_has_no_identifier_prefix(self):
        # C++ what() starts with CORA:wrongValue: ; Python names the identifier by the class
        with self.assertRaises(cora.errors.DimensionMismatch) as caught:
            cora.sets.Zonotope(np.zeros(2), np.eye(2)).contains(np.zeros(3))
        self.assertNotIn("CORA:dimensionMismatch", str(caught.exception))
        self.assertTrue(str(caught.exception).startswith("Zonotope.contains: "))
        self.assertEqual(caught.exception.identifier, "CORA:dimensionMismatch")

    # a constructor names its class; every error carries its record
    def test_a_constructor_is_named_by_its_class(self):
        with self.assertRaises(cora.errors.WrongInputInConstructor) as caught:
            cora.sets.Zonotope(np.zeros(2), np.eye(3))
        self.assertTrue(str(caught.exception).startswith("Zonotope: "))

    # the error carries its record
    def test_the_error_carries_its_record(self):
        with self.assertRaises(cora.errors.DimensionMismatch) as caught:
            cora.sets.Zonotope(np.zeros(2), np.eye(2)).contains(np.zeros(3))
        e = caught.exception
        self.assertEqual((e.kind, e.id, e.call, e.inner_call), ("error", "dimensionMismatch",
                                                               "Zonotope.contains", ""))
        self.assertEqual(str(e), e.call + ": " + e.text)
        meanings = {name: meaning for name, _, meaning in cora._cora._error_table()}
        self.assertEqual(e.description, meanings["dimension_mismatch"])

    # the classes come from errors def
    def test_the_classes_come_from_errors_def(self):
        rows = cora._cora._error_table()
        self.assertEqual(len(cora.errors.BY_NAME), len(rows))
        self.assertEqual(set(cora.errors._BASES), {name for name, _, _ in rows})
        self.assertTrue(all(meaning for _, _, meaning in rows))

    # the identifiers of the verifier have classes
    def test_the_identifiers_of_the_verifier_have_classes(self):
        self.assertTrue(issubclass(cora.errors.Deadline, TimeoutError))
        self.assertEqual(cora.errors.OutOfFloatRange.identifier, "CORA:outOfFloatRange")


@register_algorithm(LinearSys.reach, "test_warns_inside", replace=True)
def test_warns_inside(sys, problem):
    """An algorithm that calls a public function that warns."""
    box = cora.sets.Interval(np.array([-0.5]), np.array([0.5]))
    problem.initial_set.mink_diff(box)
    return ReachSet(time_interval=[problem.initial_set], time_point=[problem.initial_set])


class Warnings(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.box = cora.sets.Interval(np.array([-0.5, -0.5]), np.array([0.5, 0.5]))
        self.Z = cora.sets.Zonotope(np.zeros(2), 2 * np.eye(2))

    # the kind of a warning is its class, its record its attributes
    def test_a_warning_names_the_call_and_has_the_category(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.Z.mink_diff(self.box)
        self.assertEqual(len(caught), 1)
        self.assertTrue(issubclass(caught[0].category, cora.errors.ApproximationWarning))
        self.assertTrue(issubclass(caught[0].category, cora.CORAWarning))
        self.assertEqual(str(caught[0].message),
                         "Zonotope.mink_diff: the subtrahend is not a zonotope; enclosing it with one")
        w = caught[0].message
        self.assertEqual((w.kind, w.id, w.call), ("warning", "approximation", "Zonotope.mink_diff"))
        self.assertEqual(w.identifier, "CORA:approximation")

    # one subclass per kind of warnings def
    def test_one_subclass_per_kind_of_warnings_def(self):
        rows = cora._cora._warning_table()
        self.assertEqual([cls.identifier for cls in cora.errors.WARNINGS], [i for _, i, _ in rows])
        self.assertTrue(all(cls.__doc__ and meaning in cls.__doc__
                            for cls, (_, _, meaning) in zip(cora.errors.WARNINGS, rows, strict=True)))
        self.assertIs(cora.errors.IgnoredInputWarning, cora.errors.WARNINGS_BY_ID["ignoredInput"])

    # a filter on the kind
    def test_a_filter_on_the_kind(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", category=cora.errors.ApproximationWarning)
            self.Z.mink_diff(self.box)
        self.assertEqual(caught, [])

    # the warning is shown as a cora block
    def test_the_warning_is_shown_as_a_cora_block(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.Z.mink_diff(self.box)
        w = caught[0]
        text = warnings.formatwarning(w.message, w.category, w.filename, w.lineno)
        self.assertTrue(text.startswith("CORA warning (approximation):\n"))
        self.assertIn(" Zonotope.mink_diff: the subtrahend is not a zonotope; enclosing it with one\n",
                      text)
        self.assertTrue(text.endswith(" help: cora.help(\"Zonotope.mink_diff\")\n"), text)
        other = warnings.formatwarning(UserWarning("x"), UserWarning, "f.py", 1)
        self.assertIn("UserWarning: x", other)

    # a warning raised inside the user's call names that call first, the function that warned as hint
    def test_a_warning_inside_another_call_names_both(self):
        sys = LinearSys(np.array([[-1.0]]))
        problem = ReachProblem(initial_set=cora.sets.Zonotope(np.array([1.0]), np.array([[2.0]])),
                               t_final=1.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sys.reach(problem, "test_warns_inside")
        self.assertEqual([str(w.message).split(": ")[0] for w in caught],
                         ["LinearSys.reach (in Zonotope.mink_diff)"])

    # a filter on the category and the names, as the Python warnings take it
    def test_a_filter_on_the_category_and_the_names(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", message="Zonotope.mink_diff", category=cora.CORAWarning)
            self.Z.mink_diff(self.box)
        self.assertEqual(caught, [])


# the file also runs as a script, not only under ctest
if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
