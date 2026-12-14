"""test_line_coverage - the reading, the union, the changed-line limit and the ratchet of lines.py

Syntax:
          python tests/global/test_line_coverage.py

Checks:
          gcov JSON gives executable and executed lines of src/ and include/ only; a line is executed
          if one suite ran it; the files of one suite (the shards of CI) are one measurement; the lines a
          branch adds are counted against the covered ones; the ratchet fails below the baseline and only
          raises it; a change passes with 90% of its added lines covered or with at most 3 of them not
          covered (#560); the global floors (the library, the library without the oracle client by the
          unit suite alone, each file) pass and fail, a listed exception may only rise or leave the list,
          a new file below 70% fails (#560).

Exit code:
          0 if all pass.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       16-November-2026
# Last update:   14-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "scripts" / "coverage"))

import lines  # noqa: E402


class Lines(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name).resolve()

    def tearDown(self):
        self.dir.cleanup()

    def test_only_the_library_is_read_and_documents_are_merged(self):
        # two documents of one file, one of a test and one outside the tree
        text = gcov(self.root, "src/a.cpp", {1: 1, 2: 0}) + gcov(self.root, "src/a.cpp", {2: 3, 4: 0}) \
            + gcov(self.root, "tests/t.cpp", {1: 1}) + gcov("/usr/include", "x.h", {1: 1})
        self.assertEqual(lines.read_gcov(text, self.root), {"src/a.cpp": ([1, 2, 4], [1, 2])})

    # the union of two suites
    def test_a_line_is_executed_if_any_suite_ran_it(self):
        union = lines.merge([{"src/a.cpp": ([1, 2], [1])}, {"src/a.cpp": ([1, 2, 3], [2])}])
        self.assertEqual(union, {"src/a.cpp": ([1, 2, 3], [1, 2])})
        # three lines are too few to count as a thin file, however many ran
        self.assertEqual(lines.totals(union), (2, 3, 0))

    # the shards of CI: the files of one suite are one measurement, an empty shard adds nothing
    def test_the_files_of_one_suite_are_united(self):
        shards = [("unit", {"src/a.cpp": {"executable": [1, 2], "executed": [1]}}),
                  ("unit", {"src/a.cpp": {"executable": [1, 2, 3], "executed": [3]}}), ("unit", {}),
                  ("oracle", {"src/a.cpp": {"executable": [1, 2, 3], "executed": [2]}})]
        paths = []
        for k, (suite, files) in enumerate(shards):
            paths.append(self.root / f"{suite}-{k}.json")
            paths[-1].write_text(json.dumps({"suite": suite, "files": files}), encoding="utf-8")
        self.assertEqual(lines.load(paths), {"unit": {"src/a.cpp": ([1, 2, 3], [1, 3])},
                                             "oracle": {"src/a.cpp": ([1, 2, 3], [2])}})

    def test_a_file_of_ten_lines_below_the_limit_is_thin(self):
        ten = list(range(1, 11))
        self.assertEqual(lines.totals({"src/a.cpp": (ten, ten[:6])}), (6, 10, 1))
        self.assertEqual(lines.totals({"src/a.cpp": (ten, ten[:7])}), (7, 10, 0))

    # a repository with a base commit and a head that adds two lines
    def test_the_lines_a_branch_adds_are_counted(self):
        (self.root / "src").mkdir()
        (self.root / "src" / "a.cpp").write_text("int a;\nint b;\n", encoding="utf-8")
        git(self.root, "init", "-q", "-b", "main")
        git(self.root, "add", "src/a.cpp")
        git(self.root, "commit", "-q", "-m", "base")
        (self.root / "src" / "a.cpp").write_text("int a;\nint b;\nint c;\nint d;\n", encoding="utf-8")
        git(self.root, "commit", "-q", "-am", "head")
        added = lines.added_lines("HEAD~1", self.root)
        self.assertEqual(added, {"src/a.cpp": {3, 4}})

    def test_a_change_passes_by_its_share_or_by_the_allowance(self):
        # 8 of 10 covered: below 90%, but the 2 missed lines are within the allowance of 3
        self.assertTrue(lines.changed_passes(8, 10, 90.0, lines.MISSED_ALLOWED))
        self.assertTrue(lines.changed_passes(7, 10, 90.0, lines.MISSED_ALLOWED))
        # 4 missed of 10 fails; 27 of 30 passes by the share alone; 26 of 30 fails with an allowance of 2
        self.assertFalse(lines.changed_passes(6, 10, 90.0, lines.MISSED_ALLOWED))
        self.assertTrue(lines.changed_passes(27, 30, 90.0, 0))
        self.assertFalse(lines.changed_passes(26, 30, 90.0, 3 - 1))
        # a large change is bound by the share alone
        self.assertFalse(lines.changed_passes(890, 1000, 90.0, lines.MISSED_ALLOWED))
        self.assertTrue(lines.changed_passes(900, 1000, 90.0, lines.MISSED_ALLOWED))
        # nothing added passes
        self.assertTrue(lines.changed_passes(0, 0, 90.0, 0))

    def test_the_ratchet_fails_below_the_baseline_and_only_rises(self):
        suites = {"unit": {"src/a.cpp": ([1, 2, 3, 4], [1, 2, 3])}}
        now = lines.baseline_numbers(suites)
        self.assertEqual(now["unit"], {"percent": 75.0, "thin_percent": 0.0})
        self.assertEqual(now["combined"], now["unit"])
        # thin files are a share of the files with enough lines; the oracle suite alone has no baseline
        many = list(range(1, 11))
        files = {"src/a.cpp": (many, many), "src/b.cpp": (many, many[:5]), "src/c.cpp": ([1], [])}
        now = lines.baseline_numbers({"unit": files, "oracle": files})
        self.assertEqual(sorted(now), ["combined", "unit"])
        self.assertEqual(now["unit"]["thin_percent"], 50.0)
        # a baseline file, written by hand here, and compared with a run that is worse
        lines.BASELINE, saved = self.root / "lines.json", lines.BASELINE
        try:
            lines.BASELINE.write_text(json.dumps({"unit": {"percent": 80.0, "thin_percent": 0.0}}), encoding="utf-8")
            data = self.root / "unit.json"
            data.write_text(json.dumps({"suite": "unit", "files": {"src/a.cpp": {
                "executable": [1, 2, 3, 4], "executed": [1, 2, 3]}}}), encoding="utf-8")
            self.assertEqual(lines.command_ratchet(argparse.Namespace(files=[str(data)], update=False)), 1)
            # the update never lowers it
            lines.command_ratchet(argparse.Namespace(files=[str(data)], update=True))
            self.assertEqual(json.loads(lines.BASELINE.read_text())["unit"]["percent"], 80.0)
        finally:
            lines.BASELINE = saved


def lines_of(count, executed):
    """(executable, executed) of a file with `count` lines of which the first `executed` ran."""
    numbers = list(range(1, count + 1))
    return numbers, numbers[:executed]


class Floors(unittest.TestCase):
    def test_the_library_floor_passes_and_fails(self):
        self.assertEqual(lines.floor_failures({"unit": {"src/a.cpp": lines_of(100, 90)}}, {}), [])
        failed = lines.floor_failures({"unit": {"src/a.cpp": lines_of(100, 89)}}, {})
        self.assertEqual(len(failed), 2)  # the unit suite alone is the whole library here
        # the oracle suite closes the gap of the unit suite: the library by both suites passes
        both = {"unit": {"src/a.cpp": lines_of(100, 85), "src/global/oracle/o.cpp": lines_of(100, 0)},
                "oracle": {"src/a.cpp": lines_of(100, 85), "src/global/oracle/o.cpp": lines_of(100, 100)}}
        failed = lines.floor_failures(both, {})
        self.assertEqual(len(failed), 1)
        self.assertIn("without src/global/oracle/", failed[0])

    def test_the_unit_floor_excludes_the_oracle_client(self):
        # the client is unexecuted by the unit suite, everything else is at 90%: the floor holds
        unit = {"src/a.cpp": lines_of(100, 90), "src/global/oracle/o.cpp": lines_of(100, 0)}
        self.assertEqual(lines.floor_failures({"unit": unit, "oracle": {"src/global/oracle/o.cpp": lines_of(100, 100)}},
                                              {"src/global/oracle/o.cpp": 0}), [])
        # one line fewer outside the client fails it, whatever the oracle suite runs
        unit["src/a.cpp"] = lines_of(100, 89)
        oracle = {"src/a.cpp": lines_of(100, 100), "src/global/oracle/o.cpp": lines_of(100, 100)}
        failed = lines.floor_failures({"unit": unit, "oracle": oracle}, {})
        self.assertEqual(len(failed), 1)
        self.assertIn("the unit tests", failed[0])

    def test_a_file_floor_passes_and_fails(self):
        big = {"src/big.cpp": lines_of(1000, 1000)}
        self.assertEqual(lines.floor_failures({"unit": {**big, "src/a.cpp": lines_of(10, 7)}}, {}), [])
        failed = lines.floor_failures({"unit": {**big, "src/a.cpp": lines_of(10, 6)}}, {})
        self.assertEqual(len(failed), 1)
        self.assertIn("a new file below 70%", failed[0])
        # a file of fewer than 10 lines is never thin
        self.assertEqual(lines.floor_failures({"unit": {**big, "src/a.cpp": lines_of(9, 0)}}, {}), [])

    def test_the_file_floor_counts_both_suites(self):
        suites = {"unit": {"src/big.cpp": lines_of(1000, 1000), "src/a.cpp": lines_of(10, 5)},
                  "oracle": {"src/a.cpp": ([*range(1, 11)], [6, 7, 8, 9])}}
        self.assertEqual(lines.floor_failures(suites, {}), [])

    def test_an_exception_may_rise_but_never_fall(self):
        big = {"src/big.cpp": lines_of(1000, 1000)}
        exceptions = {"src/a.cpp": 50.0}
        for executed, ok in ((5, True), (6, True), (7, True), (4, False), (0, False)):
            failed = lines.floor_failures({"unit": {**big, "src/a.cpp": lines_of(10, executed)}}, exceptions)
            self.assertEqual(failed == [], ok, (executed, failed))
        # a file that is not listed is new
        self.assertTrue(lines.floor_failures({"unit": {**big, "src/b.cpp": lines_of(10, 4)}}, exceptions))

    def test_the_ratchet_holds_the_floors_and_update_shrinks_the_exceptions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            saved, lines.BASELINE = lines.BASELINE, root / "lines.json"
            try:
                def measure(a_executed):
                    files = {"src/big.cpp": lines_of(1000, 1000), "src/a.cpp": lines_of(10, a_executed)}
                    data = root / "unit.json"
                    data.write_text(json.dumps({"suite": "unit", "files": {n: {"executable": a, "executed": b}
                                                                           for n, (a, b) in files.items()}}),
                                    encoding="utf-8")
                    return argparse.Namespace(files=[str(data)], update=False)

                def exceptions():
                    return json.loads(lines.BASELINE.read_text())["exceptions"]

                # no baseline yet: the floors hold nevertheless, and the first update lists the thin file
                self.assertEqual(lines.command_ratchet(measure(5)), 1)
                lines.command_ratchet(argparse.Namespace(**{**vars(measure(5)), "update": True}))
                self.assertEqual(exceptions(), {"src/a.cpp": 50.0})
                self.assertEqual(lines.command_ratchet(measure(5)), 0)
                self.assertEqual(lines.command_ratchet(measure(3)), 1)
                # a rise is kept, a fall back to the old value then fails
                lines.command_ratchet(argparse.Namespace(**{**vars(measure(6)), "update": True}))
                self.assertEqual(exceptions(), {"src/a.cpp": 60.0})
                self.assertEqual(lines.command_ratchet(measure(5)), 1)
                # above 70% the file leaves the list, and a later fall is a new file below the floor
                lines.command_ratchet(argparse.Namespace(**{**vars(measure(8)), "update": True}))
                self.assertEqual(exceptions(), {})
                self.assertEqual(lines.command_ratchet(measure(6)), 1)
            finally:
                lines.BASELINE = saved


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def gcov(root, name, counts):
    """One gcov document for the file `name` of `root` with {line: count}."""
    entry = {"file": f"{root}/{name}", "lines": [{"line_number": n, "count": c} for n, c in counts.items()]}
    return json.dumps({"current_working_directory": str(root), "files": [entry]})


def git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
