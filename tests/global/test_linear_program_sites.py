"""test_linear_program_sites - docs/linear_programs.md lists every unchecked linear program

A call linprog(lp, false) takes the solver's answer as it is, on the backend lean too. The page says
for each file with such a call why that is safe; this test fails for a file that is missing there,
and for one that is listed without a call.
"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CALL = re.compile(r"\blinprog\(")


def unchecked(text):
    """Whether a source has a call of linprog whose last argument is false."""
    for call in CALL.finditer(text):
        depth, end = 1, call.end()
        while depth and end < len(text):
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        if re.search(r",\s*false\s*\)$", text[call.start():end]):
            return True
    return False


class Sites(unittest.TestCase):
    def test_the_page_lists_the_files_with_an_unchecked_call(self):
        source = ROOT / "src"
        found = {p.relative_to(source).as_posix() for p in source.rglob("*.cpp")
                 if unchecked(p.read_text(encoding="utf-8"))}
        page = (ROOT / "docs" / "linear_programs.md").read_text(encoding="utf-8")
        listed = set(re.findall(r"^\| `([\w/]+\.cpp)` \|", page, re.M))
        self.assertGreater(len(found), 20)
        self.assertEqual(found, listed)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
