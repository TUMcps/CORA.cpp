"""test_customizable - every parameter that chooses a method takes an own one, or is on a list

Runs the check of scripts/customizable.py on the module and the sources, and on lists with one
deliberate error each, so that the check itself is known to notice them.

Run: python3 -m unittest discover -s tests/python"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import sys
import unittest
from pathlib import Path

import cora


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import customizable  # noqa: E402  a script of the repository


class TestCustomizable(unittest.TestCase):
    """The rule on the library, and the rule on deliberate errors."""

    def test_the_library(self):
        """Each parameter that offers names has a table, or a decision on the list."""
        found = customizable.problems(customizable.offered(cora), customizable.registered(cora),
                                      customizable.compared(), customizable.load())
        self.assertEqual(found, [], "\n".join(found))

    def test_errors_are_noticed(self):
        """A new parameter, no reason, entries that are done or twice, a comparison beside a table."""
        offers, tables = {"A.f:method": ["x"], "A.g:type": ["y"]}, {"A.h:method"}
        fixed, still_open = {"A.g:type": "a side"}, {"A.f:method": "enclosure"}
        self.assertEqual(
            customizable.problems(offers, tables, [], {"fixed": fixed, "open": still_open}), [])
        for lists, lines, text in [
                ({"fixed": fixed, "open": {}}, [], "nobody decided"),
                ({"fixed": {"A.g:type": " "}, "open": still_open}, [], "without a reason"),
                ({"fixed": {**fixed, "A.f:method": "no"}, "open": still_open}, [], "fixed and open"),
                ({"fixed": fixed, "open": {**still_open, "A.h:method": ""}}, [], "has a table now"),
                ({"fixed": fixed, "open": {**still_open, "A.i:method": ""}}, [], "offers no names"),
                ({"fixed": fixed, "open": still_open}, ["src/a.cpp:3"], "beside its table")]:
            found = customizable.problems(offers, tables, lines, lists)
            self.assertEqual(len(found), 1, found)
            self.assertIn(text, found[0])

    def test_the_options_of_algorithms_count(self):
        """An option with a fixed list, and the method of the guards; no numbers, no own algorithms."""
        offers = customizable.offered(cora)
        self.assertIn("alg.backward_ae.time", offers)
        self.assertIn("alg.standard.guard_intersect", offers)
        self.assertIn("alg.standard.guard_intersect", customizable.registered(cora))
        self.assertNotIn("alg.standard.time_step", offers)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
