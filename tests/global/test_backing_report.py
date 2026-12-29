"""test_backing_report - the gcov parsing and the tag-to-row mapping of scripts/coverage/benchmarks.py

Syntax:
          python tests/global/test_backing_report.py

Checks:
          on a fixture of gcov JSON and a small fake tree: the files with an executed line are read
          (relative, only src/ and include/); a file's CORA tags give its rows and a `CORA.cpp only`
          file is listed apart; the counts per status come from the committed statuses; a row out of
          scope in CORALean, or not comparable with it, is in neither the numerator nor the
          denominator; the report
          and the README table are rendered, spliced between their markers and stable on a second run.

Exit code:
          0 if all pass.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       09-November-2026
# Last update:   22-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "scripts" / "coverage"))
sys.path.insert(0, str(ROOT / "scripts" / "paper"))

import benchmarks as bench  # noqa: E402
import status_figure as figure  # noqa: E402


class BackingReport(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        make_tree(self.root)

    def tearDown(self):
        self.dir.cleanup()

    def test_gcov_files_with_an_executed_line(self):
        text = GCOV.replace("ROOT", self.root.as_posix())
        # two documents in a row, as `gcov --stdout` prints them; outside src/ and include/ is ignored
        files = bench.parse_gcov(text + "\n" + text, self.root)
        self.assertEqual(files, {"src/center.cpp": [3], "src/helper.cpp": [3], "src/plus.cpp": [4]})

    # a function that only shows an object has a segment of its own, unless it is certified
    def test_display_functions_have_their_own_segment(self):
        status = {"contSet/zonotope/plot": "property", "contSet/zonotope/display": "oracle",
                  "contSet/zonotope/getPrintSetInfo": "untested", "contSet/zonotope/center": "property",
                  "contSet/contSet/plotRandPoint": "property", "contSet/zonotope/isequal": "out-of-scope"}
        counts = figure.count(status, status)
        self.assertEqual(counts, {"oracle": 1, "partial": 0, "property": 1, "ported": 1, "todo": 0, "display": 2})
        # the legend names what is not translated or tested only while a bar has it
        self.assertIn("ported", [s for s, *_ in figure.in_legend([counts])])
        named = [s for s, *_ in figure.in_legend([{**counts, "ported": 0}])]
        self.assertEqual(named, ["oracle", "partial", "property", "display"])

    # a certificate with a restriction has its own segment and still counts in the share
    def test_partial_certificates_have_their_own_segment(self):
        rows = [f"contSet/zonotope/{m}" for m in ("plus", "contains_", "randPoint_", "zonotope")]
        kinds = {rows[1]: "one-sided", rows[2]: "reals", rows[3]: "constructor"}
        counts = figure.count(rows, dict.fromkeys(rows, "oracle"), kinds)
        self.assertEqual((counts["oracle"], counts["partial"], figure.share(counts)), (2, 2, 100.0))
        # the data of the tree: every restricted certificate of a public function is in its group's segment
        ledger = figure.cov.load_json(figure.REPO / figure.cov.FOLDER / "status.json")
        partial = [k for k, e in ledger["extended"].items() if e["kind"] in figure.PARTIAL
                   and ledger["rows"][k] == "oracle" and k.split("/")[0] in figure.cov.GROUP_ORDER
                   and not figure.cov.cora_rows.is_private(k)]
        totals = figure.load()["totals"].values()
        self.assertEqual(sum(c["partial"] for c in totals), len(partial))
        # the lines of (b): the certified ones less those with a full certificate
        lines = {**dict.fromkeys((*figure.cov.STATUSES, "not_run", "open_miss"), 0), "oracle": 10, "rounded": 7,
                 "instances": 1, "suggestions": 0, "untagged": 0, "left_out": 0, "excluded": {}}
        entry = figure.tally(lines)
        self.assertEqual((entry["oracle"], entry["partial"]), (7, 3))

    def test_lines_count_once_by_the_worst_status_of_their_file(self):
        # plus is oracle, center is property, plain has no tag; a line of two instances counts once
        (self.root / "src" / "plain.cpp").write_text("int y;\n", encoding="utf-8")
        measured = {"A": {"lines": {"src/plus.cpp": [3, 4], "src/center.cpp": [3], "src/plain.cpp": [1]}},
                    "B": {"lines": {"src/plus.cpp": [4, 5], "src/helper.cpp": [3]}}, "C": {"skipped": "x"}}
        counts = bench.line_counts(measured, STATUS, GROUPS, self.root)
        self.assertEqual((counts["oracle"], counts["property"], counts["untagged"], counts["left_out"]),
                         (3, 1, 2, 0))
        # the rows of a file that CORALean marks out of scope are left out
        lean = {"contSet/zonotope/center": {"status": "out-of-scope"}}
        counts = bench.line_counts(measured, STATUS, GROUPS, self.root, lean)
        self.assertEqual((counts["oracle"], counts["property"], counts["left_out"]), (3, 0, 1))

    def test_tags_give_rows_and_only_files(self):
        rows, only = bench.rows_of_files(self.root, ["src/plus.cpp", "src/center.cpp", "src/helper.cpp"], GROUPS)
        self.assertEqual(rows, ["contSet/zonotope/center", "contSet/zonotope/plus"])
        self.assertEqual(only, ["src/helper.cpp"])

    def test_counts_use_the_committed_status(self):
        measured = {"A": {"lines": {"src/plus.cpp": [3], "src/center.cpp": [3], "src/helper.cpp": [3]}},
                    "B": {"skipped": "over 9 s"}}
        summary = bench.summarize(measured, STATUS, GROUPS, self.root)
        self.assertEqual((summary["A"]["oracle"], summary["A"]["total"]), (1, 2))
        self.assertEqual(summary["A"]["counts"]["property"], 1)
        self.assertEqual(summary["B"], {"skipped": "over 9 s"})

    # a driver includes a header that names every algorithm
    def test_a_header_counts_only_with_the_source_that_implements_it(self):
        # the header names plus and center; only plus.cpp ran, and center.cpp implements center
        (self.root / "include").mkdir()
        (self.root / "include" / "all.h").write_text(
            "// all - x\n//\n// CORA: contSet/@zonotope/plus.m\n// CORA: contSet/@zonotope/center.m\n\nint x;\n",
            encoding="utf-8")
        rows, _ = bench.rows_of_files(self.root, ["include/all.h", "src/plus.cpp"], GROUPS)
        self.assertEqual(rows, ["contSet/zonotope/plus"])

    # the denominator of the bit-exact count
    def test_rows_out_of_scope_in_CORALean_leave_the_denominator(self):
        measured = {"A": {"lines": {"src/plus.cpp": [3], "src/center.cpp": [3]}}}
        lean = {"contSet/zonotope/center": {"status": "out-of-scope"}}
        s = bench.summarize(measured, STATUS, GROUPS, self.root, lean)["A"]
        self.assertEqual((s["oracle"], s["total"], s["lean_out"], s["eligible"]), (1, 2, 1, 1))
        self.assertIn("| A | 1/1 | 0 | 1 |", bench.render_table({"A": s}))

    # a bit-exact row that CORALean marks out of scope is in neither the numerator nor the denominator
    def test_a_bit_exact_row_out_of_scope_in_CORALean_leaves_the_numerator(self):
        measured = {"A": {"lines": {"src/plus.cpp": [3], "src/center.cpp": [3]}}}
        lean = {"contSet/zonotope/plus": {"status": "out-of-scope"}}
        s = bench.summarize(measured, STATUS, GROUPS, self.root, lean)["A"]
        self.assertEqual((s["oracle"], s["lean_out"], s["eligible"]), (0, 1, 1))
        # a plumbing row (dim) at oracle, out of scope in CORALean: counted once, apart, never bit-exact
        status = {**STATUS, "contSet/zonotope/dim": "oracle"}
        groups = {**GROUPS, "contSet": {"zonotope": ["center", "plus", "dim"]}}
        (self.root / "src" / "dim.cpp").write_text(
            "// dim - x\n//\n// CORA: contSet/@zonotope/dim.m\n\nint x;\n", encoding="utf-8")
        lean = {"contSet/zonotope/dim": {"status": "out-of-scope"}}
        s = bench.summarize({"A": {"lines": {"src/center.cpp": [3], "src/dim.cpp": [3]}}}, status, groups,
                            self.root, lean)["A"]
        self.assertEqual((s["oracle"], s["plumbing"], s["lean_out"], s["eligible"]), (0, 0, 1, 1))

    # a row of CORA.cpp's ledger that is not comparable with CORALean counts as one out of scope there
    def test_rows_not_comparable_with_CORALean_leave_the_denominator(self):
        measured = {"A": {"lines": {"src/plus.cpp": [3], "src/center.cpp": [3]}}}
        apart = {"contSet/zonotope/plus": "no solver"}
        s = bench.summarize(measured, STATUS, GROUPS, self.root, {}, apart)["A"]
        self.assertEqual((s["oracle"], s["lean_out"], s["eligible"], s["property"]), (0, 1, 1, 1))

    # constructors and accessors have nothing to compare bit for bit
    def test_plumbing_rows_leave_the_denominator(self):
        for key in ["contSet/zonotope/zonotope", "contSet/contSet/contSet", "contSet/zonotope/dim",
                    "contSet/zonotope/generators", "contSet/polytope/isemptyobject",
                    "contSet/contSet/representsa_emptyObject", "contSet/contSet/reorder"]:
            self.assertTrue(bench.is_plumbing(key), key)
        for key in ["contSet/zonotope/plus", "contDynamics/linearSys/reach", "contSet/zonotope"]:
            self.assertFalse(bench.is_plumbing(key), key)
        # the bit-exact center is no plumbing; the plumbing row is neither in numerator nor denominator
        status = {**STATUS, "contSet/zonotope/zonotope": "oracle"}
        groups = {**GROUPS, "contSet": {"zonotope": ["center", "plus", "zonotope"]}}
        (self.root / "src" / "ctor.cpp").write_text(
            "// ctor - x\n//\n// CORA: contSet/@zonotope/zonotope.m\n\nint x;\n", encoding="utf-8")
        measured = {"A": {"lines": {"src/plus.cpp": [3], "src/ctor.cpp": [3]}}}
        s = bench.summarize(measured, status, groups, self.root)["A"]
        self.assertEqual((s["total"], s["plumbing"], s["eligible"], s["oracle"]), (2, 1, 1, 1))

    # the column of the main tables is the summary, cell by cell
    def test_the_main_tables_are_filled_from_the_summary(self):
        measured = {"A": {"lines": {"src/plus.cpp": [3], "src/center.cpp": [3]}}, "B-c": {"skipped": "x"}}
        summary = bench.summarize(measured, STATUS, GROUPS, self.root)
        readme = ("| instance | expected | oracle check (rows) | CORA [s] |\n|---|---|---|---|\n"
                  "| A | 1 | 9/9 bit-exact, 9 property | 5 |\n| B c | 1 | old | 6 |\n\ntext | x | y |\n")
        filled = bench.fill_main_tables(readme, summary).split("\n")
        self.assertEqual(filled[2], "| A | 1 | 1/2 bit-exact, 1 property | 5 |")
        self.assertEqual(filled[3], "| B c | 1 | old | 6 |")
        self.assertEqual(filled[5], "text | x | y |")
        self.assertIn("Over the 1 instances, 1 of 2 rows (50.0%)", bench.render_overall(summary))

    # a private function is a row of its class, counted like any other
    def test_a_private_function_is_a_row(self):
        (self.root / "src" / "priv_x.cpp").write_text(
            "// priv_x - x\n//\n// CORA: contDynamics/@linearSys/private/priv_x.m\n\nint x;\n", encoding="utf-8")
        groups = {**GROUPS, "contDynamics": {"linearSys": ["priv_x"]}}
        s = bench.summarize({"A": {"lines": {"src/priv_x.cpp": [3]}}}, STATUS, groups, self.root)["A"]
        self.assertEqual((s["total"], s["eligible"], s["counts"]["todo"]), (1, 1, 1))
        self.assertEqual(s["rows"], {"contDynamics/linearSys/priv_x": "todo"})

    # a row of CORA.cpp's ledger counts in the lines, an excluded kind by its name
    def test_ledger_rows_and_excluded_kinds_in_the_lines(self):
        (self.root / "docs" / "coverage").mkdir(parents=True)
        (self.root / "docs" / "coverage" / "coracpp-algorithms.json").write_text(json.dumps({
            "rows": {"coracpp/global/linprog": {"description": "a solver"}},
            "excluded": [{"kind": "threads", "reason": "x", "paths": ["src/threads.cpp"]}]}), encoding="utf-8")
        (self.root / "src" / "linprog.cpp").write_text(
            "// linprog - x\n//\n// CORA.cpp: coracpp/global/linprog\n\nint x;\n", encoding="utf-8")
        (self.root / "src" / "threads.cpp").write_text("// threads - x\n\nint x;\n", encoding="utf-8")
        (self.root / "src" / "plain.cpp").write_text("int y;\n", encoding="utf-8")
        status = {**STATUS, "coracpp/global/linprog": "property"}
        measured = {"A": {"lines": {"src/plus.cpp": [3], "src/linprog.cpp": [3, 4], "src/threads.cpp": [3],
                                    "src/plain.cpp": [1]}}}
        counts = bench.line_counts(measured, status, GROUPS, self.root)
        self.assertEqual((counts["oracle"], counts["property"], counts["untagged"]), (1, 2, 1))
        self.assertEqual(counts["excluded"], {"threads": 1})
        s = bench.summarize(measured, status, GROUPS, self.root)["A"]
        self.assertEqual(s["ledger"], {"coracpp/global/linprog": "property"})

    # a suggestion leaves the count, certified and not, and has a number of its own
    def test_the_lines_of_a_suggestion_are_counted_apart(self):
        (self.root / "docs" / "coverage").mkdir(parents=True)
        (self.root / "docs" / "coverage" / "coracpp-algorithms.json").write_text(json.dumps({
            "suggestions": [{"rows": ["contSet/zonotope/center"], "files": ["src/center.cpp"]}]}), encoding="utf-8")
        measured = {"A": {"lines": {"src/plus.cpp": [3], "src/center.cpp": [3, 4]}},
                    "B": {"lines": {"src/center.cpp": [4, 5]}}}
        counts = bench.line_counts(measured, STATUS, GROUPS, self.root)
        self.assertEqual((counts["suggestions"], counts["oracle"], counts["property"]), (3, 1, 0))
        # the same number in the table of benchmarks.md and in the data of panel (b)
        table = {"AFF": {"instances": 2, **counts}}
        self.assertIn("| AFF | 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |", bench.render_lines(table))
        self.assertEqual(figure.tally(table["AFF"])["suggestions"], 3)

    # panel (b): the lines per category, from the instances of each
    def test_lines_by_category(self):
        (self.root / "examples" / "benchmarks").mkdir(parents=True)
        (self.root / "examples" / "benchmarks" / "README.md").write_text(
            "## AFF results\n\n| instance | x |\n|---|---|\n| A1 | 1 |\n\n## NLN results\n\n"
            "| instance | x |\n|---|---|\n| B1 | 1 |\n", encoding="utf-8")
        (self.root / "docs" / "coverage").mkdir(parents=True)
        measured = {"A1": {"lines": {"src/plus.cpp": [3]}}, "B1": {"lines": {"src/center.cpp": [3, 4]}},
                    "B1-script": {"skipped": "x"}}
        table = bench.lines_by_category(self.root, measured, STATUS, GROUPS)
        self.assertEqual(list(table), ["AFF", "NLN", "AINNCS"])
        self.assertEqual((table["AFF"]["instances"], table["AFF"]["oracle"], table["AFF"]["property"]), (1, 1, 0))
        self.assertEqual((table["NLN"]["instances"], table["NLN"]["oracle"], table["NLN"]["property"]), (1, 0, 2))
        self.assertEqual(table["AINNCS"]["instances"], 0)

    # a PR that deletes or renames a measured source must say which instances to measure again
    def test_a_missing_file_names_the_instances_to_measure_again(self):
        measured = {"A": {"lines": {"src/plus.cpp": [3], "src/gone.cpp": [3]}}, "B": {"lines": {"src/center.cpp": [3]}},
                    "C": {"skipped": "x"}, "D": {"lines": {"src/old.cpp": [3], "src/gone.cpp": [3]}}}
        text = "\n".join(bench.missing_files(self.root, measured))
        self.assertIn("A: src/gone.cpp no longer exists", text)
        self.assertIn("D: src/old.cpp no longer exists", text)
        self.assertNotIn("B:", text)
        self.assertIn("benchmarks.py --only A --only D", text)
        self.assertEqual(bench.missing_files(self.root, {"B": measured["B"], "C": measured["C"]}), [])

    # a line that is a comment today was measured before the file changed: it would count as not run
    def test_a_moved_line_names_the_instances_to_measure_again(self):
        (self.root / "src" / "moved.cpp").write_text("// a comment\n\nint f() { return 1; }\n", encoding="utf-8")
        measured = {"A": {"lines": {"src/moved.cpp": [3]}}, "B": {"lines": {"src/moved.cpp": [1, 3]}},
                    "C": {"lines": {"src/moved.cpp": [4000]}}, "D": {"skipped": "x"}}
        text = "\n".join(bench.moved_lines(self.root, measured))
        self.assertIn("src/moved.cpp: its lines moved after they were measured for B, C", text)
        self.assertIn("benchmarks.py --only B --only C", text)
        self.assertEqual(bench.moved_lines(self.root, {"A": measured["A"], "D": measured["D"]}), [])

    def test_files_flag_fails_on_a_benchmarks_json_with_a_missing_file(self):
        (self.root / "docs" / "coverage").mkdir(parents=True)
        (self.root / "docs" / "coverage" / "benchmarks.json").write_text(
            json.dumps({"instances": {"A": {"lines": {"src/gone.cpp": [3]}}}}), encoding="utf-8")
        script = ROOT / "scripts" / "coverage" / "benchmarks.py"
        # a copy of the script under the fake root: REPO is the root two levels above it
        (self.root / "scripts" / "coverage").mkdir(parents=True)
        for source in script.parent.glob("*.py"):
            (self.root / "scripts" / "coverage" / source.name).write_text(
                source.read_text(encoding="utf-8"), encoding="utf-8")
        run = subprocess.run([sys.executable, str(self.root / "scripts" / "coverage" / "benchmarks.py"), "--files"],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertIn("A: src/gone.cpp no longer exists", run.stdout, run.stderr)
        self.assertIn("benchmarks.py --only A", run.stdout)

    def test_report_and_table_are_rendered_and_spliced(self):
        measured = {"A": {"lines": {"src/plus.cpp": [3], "src/center.cpp": [3]}}}
        summary = bench.summarize(measured, STATUS, GROUPS, self.root)
        markdown = bench.render_markdown(summary, {"contSet/zonotope/center": {"status": "float"}})
        self.assertIn("| A | 2 | 1 | 1 |", markdown)
        self.assertIn("| `contSet/zonotope/center` | property | float | 1 | A |", markdown)
        # the table of the README, and the markers around it
        table = bench.render_table(summary)
        self.assertIn("| A | 1/2 | 1 |", table)
        once = bench.splice("# Title\n", table)
        self.assertEqual(bench.splice(once, table), once)
        self.assertIn(bench.BEGIN, once)
        # a changed table replaces the old one and keeps the text around it
        other = bench.splice(once + "\nafter\n", "| x |")
        self.assertTrue(other.startswith("# Title") and other.endswith("\nafter\n"))
        self.assertNotIn("| A | 1/2 |", other)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

INVENTORY = {"zonotope": ["center", "plus"]}

GROUPS = {"contSet": INVENTORY, "contDynamics": {}, "hybridDynamics": {}, "nn": {}, "specification": {},
          "others": {}}

STATUS = {"contSet/zonotope/plus": "oracle", "contSet/zonotope/center": "property"}

GCOV = json.dumps({"current_working_directory": "ROOT/build", "files": [
    {"file": "../src/plus.cpp", "lines": [{"line_number": 3, "count": 0}, {"line_number": 4, "count": 7}]},
    {"file": "../src/center.cpp", "lines": [{"line_number": 3, "count": 2}]},
    {"file": "../src/helper.cpp", "lines": [{"line_number": 3, "count": 1}]},
    {"file": "../src/never.cpp", "lines": [{"line_number": 3, "count": 0}]},
    {"file": "/usr/include/c++/vector", "lines": [{"line_number": 1, "count": 9}]}]})


def make_tree(root):
    """Sources: plus (one row), center (one row), helper (CORA.cpp only), never (not executed)."""
    for name, tag in [("plus", "// CORA: contSet/@zonotope/plus.m"),
                      ("center", "// CORA: contSet/@zonotope/center.m"),
                      ("helper", "// CORA.cpp only: a helper"), ("never", "// CORA: contSet/@zonotope/plus.m")]:
        (root / "src").mkdir(exist_ok=True)
        (root / "src" / f"{name}.cpp").write_text(f"// {name} - x\n//\n{tag}\n\nint x;\n", encoding="utf-8")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
