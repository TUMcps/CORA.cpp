"""test_certified_lines - which lines scripts/coverage/certified_lines.py counts as certified

Syntax:
          python tests/global/test_certified_lines.py

Checks:
          on a small tree: a line counts only if a certificate test ran it; an open miss takes out its whole
          function, also from inside a lambda, and nothing beside it; caught, harmless and unrun errors take
          out nothing; the place of an error is where its text changes, not its context; the count of the
          benchmarks uses it for proven files only; check names a changed file, a text that is gone, a second
          use of an id, an unknown verdict, a test that does not exist and a verdict without its evidence; the
          lines and functions of gcov's output; replay.py finds the objects of the library and those that
          read a file.

Exit code:
          0 if all pass.
"""

# Authors:       Claude Opus 5.6
# Written:       24-December-2026
# Last update:   25-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "scripts" / "coverage"))

import benchmarks as bench  # noqa: E402
import certified_lines as cl  # noqa: E402
import replay  # noqa: E402


# two functions, the first with a lambda, and their ranges as gcov gives them
SOURCE = """// plus - x
// CORA: contSet/@zonotope/plus.m
int f(int a) {
    auto g = [&](int b) {
        return a + b;
    };
    return g(2);
}
int h(int a) {
    return a - 1;
}
"""
FUNCTIONS = [[3, 8], [4, 6], [9, 11]]


# one entry of docs/coverage/mutations, an open miss unless `changes` says otherwise
def error(**changes):
    return {"id": "A-1", "file": "src/plus.cpp", "function": "f", "old": "return a + b;", "new": "return a - b;",
            "tests": [], "what": "sign", "verdict": "B", "reason": "", **changes}


class CertifiedLines(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        (self.root / "src").mkdir()
        (self.root / "docs" / "coverage" / "mutations").mkdir(parents=True)
        (self.root / "src" / "plus.cpp").write_text(SOURCE, encoding="utf-8")
        (self.root / "tests" / "global" / "oracle").mkdir(parents=True)
        for test in ("test_plus", "global/oracle/test_lean_plus"):
            (self.root / "tests" / f"{test}.cpp").write_text("", encoding="utf-8")
        self.write_measurement([3, 4, 5, 7, 9])
        self.write_errors(error(verdict="G"))

    def tearDown(self):
        self.dir.cleanup()

    # the committed files: what the certificate tests ran, and the deliberate errors
    def write_measurement(self, lines):
        entry = {"sha256": cl.digest(self.root / "src" / "plus.cpp"), "lines": lines, "functions": FUNCTIONS}
        (self.root / "docs" / "coverage" / cl.DATA).write_text(
            json.dumps({"tests": 1, "files": {"src/plus.cpp": entry}}), encoding="utf-8")

    def write_errors(self, *errors):
        # the same errors in every list, under ids of their own
        for name in cl.LISTS:
            (self.root / "docs" / "coverage" / "mutations" / f"{name}.jsonl").write_text(
                "".join(json.dumps({**e, "id": name + e["id"]}) + "\n" for e in errors), encoding="utf-8")

    def states(self):
        evidence = cl.load(self.root)
        return [evidence.state("src/plus.cpp", line) for line in (5, 7, 9, 10)]

    def test_a_line_counts_only_if_a_certificate_test_ran_it(self):
        self.assertEqual(self.states(), ["certified", "certified", "certified", "not_run"])
        self.assertEqual(cl.load(self.root).state("src/other.cpp", 1), "not_run")

    # the third condition of the rule
    def test_an_open_miss_takes_out_its_function(self):
        # it is inside a lambda: the function around it falls, the next one does not
        self.write_errors(error())
        self.assertEqual(self.states(), ["open_miss", "open_miss", "certified", "not_run"])

    def test_other_verdicts_take_out_nothing(self):
        self.write_errors(*(error(id=v, verdict=v, reason="x", tests=["global/oracle/test_lean_plus"]) for v in "KGS"))
        self.assertEqual(self.states(), ["certified", "certified", "certified", "not_run"])

    def test_the_place_is_where_the_text_changes(self):
        # the context starts in f, the error is in h
        old = "return g(2);\n}\nint h(int a) {\n    return a - 1;"
        self.write_errors(error(old=old, new=old.replace("- 1", "+ 1")))
        self.assertEqual(self.states(), ["certified", "certified", "open_miss", "not_run"])

    # the rule in the tables of the benchmarks
    def test_the_count_of_the_benchmarks(self):
        self.write_errors(error())
        measured = {"A": {"lines": {"src/plus.cpp": [5, 7, 9, 10]}}}
        groups = {"contSet": {"zonotope": ["plus"]}}
        count = {s: bench.line_counts(measured, {"contSet/zonotope/plus": s}, groups, self.root, None, None,
                                      cl.load(self.root)) for s in ("oracle", "property")}
        self.assertEqual([count["oracle"][k] for k in ("oracle", "open_miss", "not_run")], [1, 2, 1])
        # a file without a proof keeps its status
        self.assertEqual([count["property"][k] for k in ("property", "open_miss", "not_run")], [4, 0, 0])

    # a list that is gone would hide its misses
    def test_a_missing_list_is_refused(self):
        (self.root / "docs" / "coverage" / "mutations" / f"{cl.LISTS[0]}.jsonl").unlink()
        self.assertEqual(len(cl.check(self.root)), 1)
        self.assertRaises(ValueError, cl.load, self.root)

    # the lists themselves
    def test_check(self):
        self.write_errors(error())
        self.assertEqual(cl.check(self.root) + cl.changed_files(self.root), [])
        self.write_errors(error(), error(old="gone"), error(id="A-2", verdict="X"), error(id="A-3", verdict="S"),
                          error(id="A-4", old="return"), error(id="A-5", verdict="K"),
                          error(id="A-6", tests=["global/gone:eigen"]))
        self.assertEqual(len(cl.check(self.root)), 7 * len(cl.LISTS))
        self.write_errors(error())
        (self.root / "src" / "plus.cpp").write_text(SOURCE + "\n", encoding="utf-8")
        self.assertEqual((len(cl.check(self.root)), len(cl.changed_files(self.root))), (0, 1))

    # a unit test may catch an error in an input check only
    def test_a_caught_error_needs_a_certificate_test(self):
        for changes, problems in ((dict(tests=["test_plus"]), 1),
                                  (dict(tests=["test_plus"], input_check=True), 0),
                                  (dict(tests=["test_plus", "global/oracle/test_lean_plus:eigen"]), 0)):
            self.write_errors(error(verdict="K", **changes))
            self.assertEqual(len(cl.check(self.root)), problems * len(cl.LISTS), changes)

    # what the scripts read from other programs
    def test_gcov(self):
        document = {"current_working_directory": self.root.as_posix(), "files": [
            {"file": "src/plus.cpp", "lines": [{"line_number": 5, "count": 2}, {"line_number": 10, "count": 0}],
             "functions": [{"start_line": 3, "end_line": 8}]},
            {"file": "tests/t.cpp", "lines": [{"line_number": 1, "count": 1}], "functions": []}]}
        self.assertEqual(cl.read_gcov(json.dumps(document) * 2, self.root), {"src/plus.cpp": ({5}, {(3, 8)})})

    # benchmarks.py --carry: measured lines keep their text when a file changes
    def test_carried_lines(self):
        old = ["// f", "int f(int x) {", "    x += 1;", "    return x;", "}", "", "int g() {", "    return 2;", "}"]
        # a comment above and a new function between them: nothing that was measured changed
        new = old[:1] + ["// more"] + old[1:6] + ["int h() {", "    return 3;", "}", ""] + old[6:]
        self.assertEqual(bench.carry_lines(old, new, [2, 3, 4, 8]), ([3, 4, 5, 13], False))
        # a new line in a measured function, and in one that no instance runs
        self.assertEqual(bench.carry_lines(old, old[:3] + ["    x *= 2;"] + old[3:], [2, 3, 4]), ([2, 3, 5], True))
        self.assertEqual(bench.carry_lines(old, old[:7] + ["    h();"] + old[7:], [2, 3, 4]), ([2, 3, 4], False))
        # a measured line is gone
        self.assertEqual(bench.carry_lines(old, old[:2] + old[3:], [2, 3, 4]), ([2, 3], True))

    # replay.py: the build files, the outcome of a test
    @unittest.skipIf(os.name == "nt", "replay.py rebuilds libcora.so, on Linux only")
    def test_the_objects_of_the_replay(self):
        (self.root / "build.ninja").write_text(
            "build x.o: CXX x.cpp\n\nbuild libcora.so: LINK a.o $\n  b.o | /l/libz.so || order\n"
            "  LINK_FLAGS = -rdynamic\n  LINK_LIBRARIES = /l/libz.so  -lm\n\nbuild t: LINK t.o\n", encoding="utf-8")
        self.assertEqual(replay.link_inputs(self.root), (["a.o", "b.o"], ["/l/libz.so", "-lm"]))
        deps = "a.o: #deps 2, deps mtime 1 (VALID)\n    /r/a.cpp\n    ../r/a.h\n\nt.o: #deps 1\n    /r/a.h\n"
        self.assertEqual(replay.readers(deps, "/build"), {"/r/a.cpp": ["a.o"], "/r/a.h": ["a.o", "t.o"]})

    # a failed check before the time limit has noticed the error
    @unittest.skipIf(os.name == "nt", "replay.py rebuilds libcora.so, on Linux only")
    def test_the_outcome_of_a_replayed_test(self):
        cases = [("", 0, False, "passed"), ("FAIL: lower\n", 1, False, "failed"), ("", -9, True, "timeout"),
                 ("a\nFAIL: lower\n", -9, True, "failed"), ("", -11, False, "crashed"),
                 ("cannot open shared object file\n", 127, False, "no failed check"),
                 # the oracle did not start, or died: also where a check prints it
                 ("FAILED: CORACPP_REQUIRE_ORACLE is set, but it is off\n", 1, False, "no oracle"),
                 ("what():  the oracle process ended without answering\n", -6, False, "no oracle"),
                 ("FAIL: the oracle failed: no field c\n", 1, False, "no oracle"),
                 ("FAIL: lower\nthe oracle failed: x\n", -6, False, "failed"),
                 # ended from outside, or out of memory
                 ("", -15, False, "timeout"), ("FAIL: std::bad_alloc\n", 1, False, "timeout"),
                 ("INTERNAL PANIC: out of memory\n", 1, False, "timeout"),
                 # a check whose name speaks of memory
                 ("FAIL: small out of memory: the verdict\n", 1, False, "failed")]
        for output, code, late, expected in cases:
            self.assertEqual(replay.outcome_of(output, code, late), expected)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
