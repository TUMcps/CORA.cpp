"""test_help_json - cora.help_json gives the same pages as C++'s help_json, in both languages

The pages of a name of every kind, printed by C++ (tests/global/test_help_json --print) and returned
by Python, are the same dicts (up to the algorithms that other tests of the process registered); a page
asked for by an object is the page of its name.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.6
# Written:       14-December-2026
# Last update:   21-December-2026
# Reviewed:      ---

# CORA.cpp only: MATLAB CORA has one language.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import os
import subprocess
import unittest

import cora
from cora.dynamics import LinearSys
from cora.sets import Zonotope


BUILD = os.environ.get("CORACPP_BUILD", "")
PRINTER = os.path.join(BUILD, "tests", "global", "test_help_json")


def _cpp_pages():
    """{(language, name, argument, entry): page} of the C++ printer."""
    text = subprocess.run([PRINTER, "--print"], capture_output=True, check=True, encoding="utf-8").stdout
    # a line: "<language> <name>|<argument>|<entry>", a tab, the page
    pages = {}
    for line in text.splitlines():
        head, page = line.split("\t", 1)
        language, names = head.split(" ", 1)
        pages[(language, *names.split("|"))] = json.loads(page)
    return pages


def _built_in(page):
    """The page without the entries that this process registered (other tests register algorithms)."""
    # an entry with built_in false is dropped wherever it is
    if isinstance(page, dict):
        return {k: _built_in(v) for k, v in page.items()}
    if isinstance(page, list):
        return [_built_in(v) for v in page if not (isinstance(v, dict) and v.get("built_in") is False)]
    return page


class Parity(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(PRINTER), "no C++ build with test_help_json")
    def test_python_gives_the_pages_of_cpp(self):
        pages = _cpp_pages()
        self.assertGreater(len(pages), 10)
        for (language, name, argument, entry), page in pages.items():
            with self.subTest(language=language, name=name, argument=argument, entry=entry):
                self.assertEqual(_built_in(cora.help_json(name, argument, entry, language)), _built_in(page))


# The pages of Python --------------------------------------------------------------------------------

class Pages(unittest.TestCase):
    def test_a_page_is_the_page_of_its_name(self):
        self.assertEqual(cora.help_json(Zonotope.reduce), cora.help_json("Zonotope.reduce"))
        self.assertEqual(cora.help_json(LinearSys.reach, "alg"), cora.help_json("LinearSys.reach", "alg"))
        self.assertEqual(cora.help_json(Zonotope)["kind"], "class")

    def test_the_calls_are_python_s(self):
        page = cora.help_json("Zonotope.reduce")
        self.assertEqual(page["language"], "python")
        self.assertEqual(page["syntax"][0], "Zred = Z.reduce()")
        self.assertEqual(page["help"], 'cora.help("Zonotope.reduce")')
        self.assertEqual(page["guarantee"], "outer")
        self.assertEqual(cora.help_json("Zonotope.reduce", language="cpp")["syntax"][0], "Zred = Z.reduce();")

    def test_the_proofs(self):
        # the query of C++, by status, class (or its object) and guarantee
        proven = cora.proofs("proven", Zonotope, "outer")
        self.assertEqual(proven, cora.proofs("proven", "Zonotope", "outer"))
        self.assertIn("Zonotope.reduce", [r["name"] for r in proven["results"]])
        self.assertEqual(cora.help_json("Zonotope.plus")["proof"]["status"], "proven")
        reduce = cora.help_json("Zonotope.reduce")["proof"]
        methods = {v["name"]: v["status"] for v in reduce["variants"]}
        self.assertNotEqual(reduce["status"], "proven")
        self.assertEqual((methods["girard"], methods["scott"]), ("proven", "none"))
        # a theorem about exact arithmetic
        cosine = cora.help_json("Interval.cos")["proof"]
        self.assertEqual((cosine["status"], cosine["limits"]), ("proven", ["except for rounding errors"]))
        # an operation with algorithms is not proven as a whole
        reach = cora.help_json("LinearSys.reach")["proof"]
        self.assertNotEqual(reach["status"], "proven")
        self.assertIn("krylov", [a["name"] for a in reach["variants"]])
        # what a proven result is restricted to
        nonlinear = cora.help_json("NonlinearSys.reach")["proof"]
        self.assertTrue(any("no other real powers" in limit for limit in nonlinear["limits"]), nonlinear)
        with self.assertRaises(cora.CORAError):
            cora.proofs("maybe")

    def test_a_wrong_language_or_name_raises(self):
        with self.assertRaises(cora.CORAError):
            cora.help_json("Zonotope", language="matlab")
        with self.assertRaises(cora.CORAError):
            cora.help_json("Zonotop")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
