"""test_coverage - the checker of scripts/coverage/coverage.py: what it accepts and what it fails

Syntax:
          python tests/global/test_coverage.py

Checks:
          on a small fake tree (two CORA methods, a source, a C++ and a Python test): the clean tree
          passes; a tag to a nonexistent row, a stale table, an operation without a tag, a status
          drop, a row becoming oracle debt, a test of an unimplemented row, a property test without a
          seed, an oracle test without the helper, an oracle test of an enclosure and an
          out-of-scope row that is implemented and a row
          below property that an instance executes each fail with a clear message.

Exit code:
          0 if all pass.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.5
# Written:       02-November-2026
# Last update:   22-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "scripts" / "coverage"))

import coverage as cov  # noqa: E402


# the checker of the coverage tables, on a fake tree
class Checker(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        make_tree(self.root)

    def tearDown(self):
        self.dir.cleanup()

    def check(self, **kwargs):
        return cov.run(self.root, check=True, **kwargs)

    def assert_fails(self, text, **kwargs):
        problems, _ = self.check(**kwargs)
        self.assertTrue(any(text in p for p in problems), f"{text!r} not in {problems}")

    def test_a_clean_tree_passes_and_the_oracle_row_is_oracle(self):
        self.assertEqual(self.check(), ([], []))
        rows = json.loads((self.root / "docs/coverage/status.json").read_text())["rows"]
        self.assertEqual(rows, {"contSet/zonotope/center": "todo", "contSet/zonotope/plus": "oracle"})

    def test_a_tag_naming_no_row_fails(self):
        text = SOURCE.replace("\nint x;", "// CORA: contSet/@zonotope/nope.m\n\nint x;")
        write(self.root, "src/sets/zonotope/plus.cpp", text)
        self.assert_fails("src/sets/zonotope/plus.cpp:6: `contSet/@zonotope/nope.m` names no inventory row")

    # a tag that is no CORA file
    def test_a_tag_that_is_no_cora_file_fails(self):
        write(self.root, "tests/python/test_zonotope.py", PY_TEST + "# CORA: contSet/@zonotope/plus\n")
        self.assert_fails("is no CORA file")

    def test_a_stale_table_fails(self):
        table = self.root / "docs/coverage/contSet/zonotope.md"
        table.write_text(table.read_text() + "\nedited by hand\n")
        self.assert_fails("generated files out of date")

    def test_no_generated_file_holds_totals(self):
        for path in (self.root / "docs" / "coverage").rglob("*"):
            if path.is_file() and path.name != "cora-inventory.json":
                self.assertNotIn("**all**", path.read_text(), path)
        self.assertNotIn("oracle_debt", (self.root / "docs/coverage/status.json").read_text())

    def test_an_operation_without_a_tag_fails(self):
        write(self.root, "src/sets/zonotope/center.cpp", "// center - the center\n\nint y;\n")
        self.assert_fails("src/sets/zonotope/center.cpp: names no CORA file")

    # every implementation file of src/ is tagged, not only the operations
    def test_a_private_implementation_file_without_a_tag_fails(self):
        write(self.root, "src/global/tensor/helper.cpp", "// helper - x\n\nint z;\n")
        self.assert_fails("src/global/tensor/helper.cpp: names no CORA file")

    def test_a_reason_instead_of_a_tag_passes(self):
        write(self.root, "src/sets/zonotope/center.cpp", "// center - the center\n//\n"
              "// CORA.cpp only: batching\n\nint y;\n")
        self.assertEqual(self.check(), ([], []))

    # a private function of CORA is a row of its class
    def test_a_private_function_is_a_row(self):
        inventory = json.loads((self.root / "docs/coverage/cora-inventory.json").read_text())
        inventory["groups"]["contSet"]["zonotope"].append("priv_reduceGirard")
        write(self.root, "docs/coverage/cora-inventory.json", json.dumps(inventory))
        write(self.root, "src/sets/zonotope/priv_girard.cpp", "// priv_girard - x\n//\n"
              "// CORA: contSet/@zonotope/private/priv_reduceGirard.m\n\nint y;\n")
        problems, _ = cov.run(self.root, check=False)
        self.assertEqual(problems, [])
        rows = json.loads((self.root / "docs/coverage/status.json").read_text())["rows"]
        self.assertEqual(rows["contSet/zonotope/priv_reduceGirard"], "untested")

    # the ledger of CORA.cpp's own algorithms: rows with a status computed from the tags
    def test_a_ledger_row_takes_its_status_from_the_tags(self):
        add_ledger(self.root)
        write(self.root, "src/global/linprog.cpp", LINPROG)
        problems, _ = cov.run(self.root, check=False)
        self.assertEqual(problems, [])
        rows = json.loads((self.root / "docs/coverage/status.json").read_text())["rows"]
        self.assertEqual(rows["coracpp/global/linprog"], "untested")
        page = (self.root / "docs/coverage/coracpp-algorithms.md").read_text()
        self.assertIn("| `coracpp/global/linprog` | untested |", page)
        # a property test with a fixed seed raises it, once a C++ and a Python test declare it
        write(self.root, "tests/global/test_linprog.cpp", "// test_linprog - x\n// CORA.cpp: coracpp/global/linprog\n"
              "// PROPERTY: coracpp/global/linprog\nRng rng(4);\n")
        write(self.root, "tests/python/test_linprog.py",
              '"""test_linprog - x"""\n# CORA.cpp: coracpp/global/linprog\n')
        problems, _ = cov.run(self.root, check=False)
        self.assertEqual(problems, [])
        rows = json.loads((self.root / "docs/coverage/status.json").read_text())["rows"]
        self.assertEqual(rows["coracpp/global/linprog"], "property")

    def test_a_tag_naming_no_ledger_row_fails(self):
        add_ledger(self.root)
        write(self.root, "src/global/linprog.cpp", "// linprog - x\n//\n// CORA.cpp: coracpp/global/nope\n\nint y;\n")
        self.assert_fails("`coracpp/global/nope` is no row of docs/coverage/coracpp-algorithms.json")

    def test_a_ledger_row_that_no_source_names_fails(self):
        add_ledger(self.root)
        self.assert_fails("`coracpp/global/linprog` is tagged by no source")

    # every executed file is tagged to a row or in an excluded kind, unless the kind takes tagged files
    def test_an_executed_file_must_be_tagged_or_excluded(self):
        add_ledger(self.root)
        write(self.root, "src/global/linprog.cpp", LINPROG)
        # the mystery file is executed and tagged to nothing
        write(self.root, "src/global/mystery.cpp", "// mystery - x\n//\n// CORA.cpp only: ?\n\nint w;\n")
        # the instance executes the four files
        measured = {"A": {"lines": {name: [5] for name in ("src/sets/zonotope/plus.cpp", "src/global/linprog.cpp",
                                                          "src/global/threads.cpp", "src/global/mystery.cpp")}}}
        write(self.root, "docs/coverage/benchmarks.json", json.dumps({"instances": measured}))
        # only the mystery file fails
        problems, _ = cov.run(self.root, check=False)
        self.assertEqual([p.split(":")[0] for p in problems if "tagged to no row" in p], ["src/global/mystery.cpp"])

    def test_a_file_in_an_excluded_kind_may_not_carry_a_row(self):
        add_ledger(self.root)
        write(self.root, "src/global/linprog.cpp", LINPROG)
        ledger = json.loads((self.root / "docs/coverage/coracpp-algorithms.json").read_text())
        ledger["excluded"][0]["paths"].append("src/global/linprog.cpp")
        write(self.root, "docs/coverage/coracpp-algorithms.json", json.dumps(ledger))
        write(self.root, "docs/coverage/benchmarks.json",
              json.dumps({"instances": {"A": {"lines": {"src/global/linprog.cpp": [5]}}}}))
        self.assert_fails("is in the excluded kind `threads` of docs/coverage/coracpp-algorithms.json and tagged")

    # a kind with whatever_tags: the tags of its files are no problem
    def test_a_kind_may_leave_its_files_out_whatever_their_tags(self):
        add_ledger(self.root)
        write(self.root, "src/global/linprog.cpp", LINPROG)
        ledger = json.loads((self.root / "docs/coverage/coracpp-algorithms.json").read_text())
        ledger["excluded"][0].update(whatever_tags=True)
        ledger["excluded"][0]["paths"].append("src/global/linprog.cpp")
        write(self.root, "docs/coverage/coracpp-algorithms.json", json.dumps(ledger))
        write(self.root, "docs/coverage/benchmarks.json",
              json.dumps({"instances": {"A": {"lines": {"src/global/linprog.cpp": [5]}}}}))
        problems, _ = cov.run(self.root, check=False)
        self.assertEqual([p for p in problems if "excluded kind" in p], [])

    def test_a_pattern_that_matches_no_file_fails(self):
        add_ledger(self.root)
        write(self.root, "src/global/linprog.cpp", LINPROG)
        ledger = json.loads((self.root / "docs/coverage/coracpp-algorithms.json").read_text())
        ledger["excluded"][0]["paths"].append("src/gone/*")
        write(self.root, "docs/coverage/coracpp-algorithms.json", json.dumps(ledger))
        self.assert_fails("the pattern `src/gone/*` of `threads` matches no source file")

    # a row of a file that an instance executes is tested on random inputs or against CORALean
    def test_an_executed_row_below_property_fails(self):
        measured = {"A": {"lines": {"src/sets/zonotope/plus.cpp": [5]}}}
        write(self.root, "docs/coverage/vnncomp.json", json.dumps({"instances": measured}))
        cov.run(self.root, check=False)
        self.assertEqual(self.check(), ([], []))
        # without the test against CORALean the row is only ported
        (self.root / "tests/global/oracle/test_lean_plus.cpp").unlink()
        self.assert_fails("contSet/zonotope/plus: ported, but an ARCH-COMP or VNN-COMP instance executes")

    def test_a_status_drop_fails_unless_accepted(self):
        # a status drop
        (self.root / "tests/python/test_zonotope.py").write_text('"""test_zonotope - the class"""\n')
        (self.root / "tests/global/oracle/test_lean_plus.cpp").unlink()
        self.assert_fails("contSet/zonotope/plus: oracle -> untested: coverage may only go up")
        problems, warnings = self.check(accept_drop=["contSet/zonotope/plus"])
        self.assertFalse([p for p in problems if "may only go up" in p])
        self.assertIn("contSet/zonotope/plus: oracle -> untested: drop accepted", warnings)

    def test_writing_refuses_a_drop_and_records_an_accepted_one(self):
        (self.root / "tests/global/oracle/test_lean_plus.cpp").unlink()
        problems, _ = cov.run(self.root, check=False)
        self.assertTrue(any("may only go up" in p for p in problems))
        self.assertTrue(any("1 new rows of oracle debt" in p for p in problems))  # the drop makes debt
        problems, _ = cov.run(self.root, check=False, accept_drop=["contSet/zonotope/plus"],
                              accept_debt=True)
        self.assertEqual(problems, [])
        self.assertEqual(self.check(), ([], []))
        rows = json.loads((self.root / "docs/coverage/status.json").read_text())["rows"]
        self.assertEqual(rows["contSet/zonotope/plus"], "ported")

    def test_a_row_becoming_oracle_debt_fails_unless_accepted(self):
        write(self.root, "src/sets/zonotope/center.cpp", CENTER)
        write(self.root, "tests/sets/zonotope/test_zonotope_center.cpp",
              CPP_TEST.replace("plus", "center"))
        write(self.root, "tests/python/test_center.py",
              PY_TEST.replace("plus", "center").replace("test_zonotope", "test_center"))
        self.assert_fails("1 new rows of oracle debt (contSet/zonotope/center)")
        problems, warnings = self.check(accept_debt=True)
        self.assertFalse([p for p in problems if "oracle debt" in p])
        self.assertTrue(any("oracle debt" in w and "accepted" in w for w in warnings))

    # a constructor has no construction op in CORALean to compare with
    def test_a_constructor_is_no_oracle_debt(self):
        status = {"contSet/zonotope/zonotope": "ported", "contSet/zonotope/center": "ported"}
        lean = {k: {"status": "float"} for k in status}
        self.assertTrue(cov.is_constructor("contSet/zonotope/zonotope"))
        self.assertFalse(cov.is_constructor("contSet/zonotope/center"))
        self.assertEqual(cov.oracle_debt(status, lean), ["contSet/zonotope/center"])

    def test_a_row_not_comparable_with_cora_lean_is_no_oracle_debt(self):
        # `center` is ported, CORALean has it: debt, until it is listed as not comparable
        write(self.root, "src/sets/zonotope/center.cpp", CENTER)
        write(self.root, "tests/sets/zonotope/test_zonotope_center.cpp",
              CPP_TEST.replace("plus", "center"))
        write(self.root, "tests/python/test_center.py",
              PY_TEST.replace("plus", "center").replace("test_zonotope", "test_center"))
        status = {"contSet/zonotope/center": "ported", "contSet/zonotope/plus": "oracle"}
        self.assertEqual(cov.oracle_debt(status, LEAN["rows"]), ["contSet/zonotope/center"])
        self.assertEqual(cov.oracle_debt(status, LEAN["rows"], {"contSet/zonotope/center"}), [])
        section = cov.APART + "\n\n| Row | Reason |\n|---|---|\n| `contSet/zonotope/center` | no solver |\n"
        write(self.root, "docs/coverage/out-of-scope.md", "# Out of scope\n\n" + section)
        self.assertFalse([p for p in self.check()[0] if "oracle debt" in p])
        text = cov.summary(INVENTORY["groups"], status, LEAN["rows"], {"contSet/zonotope/center"})
        self.assertIn("| **all** | 2 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |", text)

    def test_the_summary_has_the_totals(self):
        status = json.loads((self.root / "docs/coverage/status.json").read_text())["rows"]
        text = cov.summary(INVENTORY["groups"], status, LEAN["rows"])
        self.assertIn("| **all** | 2 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |", text)
        # the totals row
        self.assertIn("contSet/zonotope", text)

    def test_a_test_of_a_row_no_source_implements_fails(self):
        write(self.root, "tests/python/test_center.py",
              '"""test_center - center"""\n# CORA: contSet/@zonotope/center.m\n')
        self.assert_fails("tests `contSet/zonotope/center`, which no source file tags")

    def test_a_property_test_needs_a_fixed_seed(self):
        write(self.root, "tests/python/test_zonotope.py", PY_TEST + "# PROPERTY: contSet/@zonotope/plus.m\n")
        self.assert_fails("a PROPERTY test draws its inputs from a fixed seed")

    def test_an_oracle_test_lives_in_an_oracle_folder(self):
        write(self.root, "tests/python/test_zonotope.py", PY_TEST + "# ORACLE: contSet/@zonotope/plus.m\n")
        self.assert_fails("an ORACLE test is in a folder `oracle/`")

    def test_an_oracle_test_uses_the_helper_and_skips_without_an_oracle(self):
        write(self.root, "tests/global/oracle/test_lean_plus.cpp",
              ORACLE_TEST.replace("oracle_testing", "testing"))
        self.assert_fails("an ORACLE test uses the helper `oracle_testing`")
        write(self.root, "tests/global/oracle/test_lean_plus.cpp",
              ORACLE_TEST.replace("available()", "ready()"))
        self.assert_fails("skips without an oracle")

    def test_an_oracle_test_is_bit_exact(self):
        write(self.root, "tests/global/oracle/test_lean_plus.cpp", ORACLE_TEST)
        # an ORACLE test is bit-exact
        write(self.root, "tests/global/oracle/test_lean_plus_bound.cpp", ORACLE_TEST)
        self.assert_fails("an ORACLE test is bit-exact at nearest")

    def test_a_tolerance_test_against_the_oracle_is_a_property(self):
        (self.root / "tests/global/oracle/test_lean_plus.cpp").unlink()
        # a CORA tag in a test *_agreement of an oracle folder: not bit-exact, so property
        write(self.root, "tests/global/oracle/test_lean_plus_agreement.cpp",
              ORACLE_TEST.replace("// ORACLE:", "// CORA:"))
        # the drop from oracle and the debt it leaves are accepted, as a pull request would
        cov.run(self.root, check=False, accept_drop=["contSet/zonotope/plus"], accept_debt=True)
        rows = json.loads((self.root / "docs/coverage/status.json").read_text())["rows"]
        self.assertEqual(rows["contSet/zonotope/plus"], "property")

    def test_an_implemented_row_is_not_out_of_scope(self):
        write(self.root, "docs/coverage/out-of-scope.md",
              "| Row | Reason |\n|---|---|\n| `contSet/zonotope/plus` | not needed |\n")
        self.assert_fails("`contSet/zonotope/plus` is implemented")

    # the ledger of out-of-scope rows
    def test_a_ledger_row_needs_a_reason_and_a_cora_row(self):
        write(self.root, "docs/coverage/out-of-scope.md",
              "| Row | Reason |\n|---|---|\n| `contSet/zonotope/center` | |\n| `contSet/zonotope/x` | r |\n")
        self.assert_fails("`contSet/zonotope/center` needs a reason")
        self.assert_fails("`contSet/zonotope/x` is no CORA row")

    # the rows that CORA.cpp implements and CORALean will not formalize
    def test_a_row_not_comparable_with_CORALean_is_implemented_and_apart(self):
        ledger = "| Row | Reason |\n|---|---|\n| `contSet/zonotope/center` | gone |\n"
        section = cov.APART + "\n\n| Row | Reason |\n|---|---|\n| `contSet/zonotope/plus` | no solver |\n"
        write(self.root, "docs/coverage/out-of-scope.md", ledger + "\n" + section)
        groups = json.loads((self.root / "docs/coverage/cora-inventory.json").read_text())["groups"]
        self.assertEqual(cov.ledger_of(self.root, groups)[0], {"contSet/zonotope/center": "gone"})
        self.assertEqual(cov.ledger_of(self.root, groups, cov.APART)[0], {"contSet/zonotope/plus": "no solver"})
        problems, _ = cov.run(self.root, check=True)
        self.assertFalse([p for p in problems if "out-of-scope.md" in p], problems)
        # a row no source tags belongs in the ledger, not apart
        write(self.root, "docs/coverage/out-of-scope.md", section.replace("plus", "center"))
        self.assert_fails("`contSet/zonotope/center` is not implemented")

    def test_the_oracle_classes_do_not_hide_the_sets(self):
        write(self.root, "src/global/python/bindings.cpp",
              'using LZ = lean::Zonotope;\n'
              'py::class_<Zonotope, ContSet>(m, "Zonotope").def("box", &Zonotope::box);\n'
              'py::class_<LZ>(m, "Zonotope").def("constr_sat", &LZ::constr_sat);\n')
        members, _, _ = cov.python_names(self.root)
        self.assertEqual(members["Zonotope"], {"box"})

    def test_an_unproven_certificate_does_not_make_a_row_oracle(self):
        # certified = proven (#641): the row needs the test's operations proven, else it drops
        certify(self.root, "unproven")
        self.assert_fails("contSet/zonotope/plus: oracle -> ported: coverage may only go up")
        # proven: the row stays oracle, and the table lists the operation
        certify(self.root, "proven")
        self.assertEqual(cov.run(self.root, check=False)[0], [])
        rows = json.loads((self.root / "docs/coverage/status.json").read_text())["rows"]
        self.assertEqual(rows["contSet/zonotope/plus"], "oracle")
        self.assertIn("zonotope.plus", (self.root / "docs/coverage/certificates.md").read_text())

    def certify_extended(self, kind):
        certify(self.root, "proven")
        data = json.loads((self.root / "docs/coverage/certificates.json").read_text())
        data["operations"]["zonotope.plus"]["status"] = kind
        row = data["tests"]["tests/global/oracle/test_lean_plus.cpp"]["rows"]["contSet/zonotope/plus"]
        row["kind"] = kind
        write(self.root, "docs/coverage/certificates.json", json.dumps(data))
        name = "tests/global/oracle/test_lean_plus.cpp"
        tag = "// ORACLE: contSet/@zonotope/plus.m"
        text = (self.root / name).read_text()
        for other in cov.EXTENDED:
            text = text.replace(f"{tag} [{other}]", tag)
        # an extended certificate without its mark fails
        write(self.root, name, text)
        self.assert_fails("mark the tag")
        write(self.root, name, text.replace(tag, f"{tag} [{kind}]"))
        self.assertEqual(cov.run(self.root, check=False, accept_drop={"contSet/zonotope/plus"},
                                 accept_debt=True)[0], [])
        self.assertIn(f"## Kind `{kind}`", (self.root / "docs/coverage/certificates.md").read_text())
        return json.loads((self.root / "docs/coverage/status.json").read_text())

    def test_an_extended_certificate_counts_for_the_overview_only(self):
        status = self.certify_extended("constructor")
        self.assertEqual(status["rows"]["contSet/zonotope/plus"], "oracle")
        # it is listed with the status it has without it
        self.assertEqual(status["extended"], {"contSet/zonotope/plus": {"kind": "constructor", "strict": "ported"}})
        self.assertEqual(cov.strict_status(status)["contSet/zonotope/plus"], "ported")
        self.assertEqual(cov.certified_share(status), (1, 0, 2, 0))
        counts = {"rounded": 0, "constructor": 1, "query": 0, "reals": 0, "checked": 0, "one-sided": 0}
        self.assertEqual(cov.kind_counts(status), counts)

    def test_a_checked_answer_counts_and_is_marked(self):
        # an answer that the oracle checks is no `rounded` certificate
        status = self.certify_extended("checked")
        self.assertEqual(status["extended"], {"contSet/zonotope/plus": {"kind": "checked", "strict": "ported"}})
        self.assertEqual(cov.kind_counts(status)["checked"], 1)
        self.assertEqual(cov.kind_counts(status)["rounded"], 0)

    def test_a_query_counts_as_certified(self):
        status = self.certify_extended("query")
        self.assertEqual(status["rows"]["contSet/zonotope/plus"], "oracle")
        self.assertEqual(status["extended"]["contSet/zonotope/plus"]["kind"], "query")
        self.assertEqual(cov.certified_share(status), (1, 0, 2, 0))

    # the switch of the kind `reals`
    def test_a_certificate_at_the_reals_counts_unless_switched_off(self):
        status = self.certify_extended("reals")
        self.assertEqual(status["rows"]["contSet/zonotope/plus"], "oracle")
        self.assertEqual(cov.certified_share(status), (1, 0, 2, 0))
        with mock.patch.object(cov, "REALS_COUNT", False):
            status = self.certify_extended("reals")
        self.assertEqual(status["rows"]["contSet/zonotope/plus"], "ported")
        self.assertEqual(status["at_reals"], ["contSet/zonotope/plus"])
        self.assertEqual(cov.certified_share(status), (0, 0, 2, 1))

    # an operation list that is out of date
    def test_an_oracle_test_the_certificates_do_not_list_is_not_certified(self):
        certify(self.root, "proven", test="tests/global/oracle/test_lean_other.cpp")
        problems, warnings = self.check()
        self.assertTrue(any("does not list" in w for w in warnings), warnings)
        self.assertTrue(any("oracle -> ported" in p for p in problems), problems)

    def test_the_decisions_override_trivial_and_split_by_variant(self):
        sys.path.insert(0, str(ROOT / "scripts" / "coverage"))
        import certificates as cert
        base = {"handler": "h", "lean": ["A.f"], "theorems": [], "status": "trivial"}
        decisions = {"overrides": {"a.g": {"status": "conditional", "reason": "assumes a model"}},
                     "trivial": {"a.h": "an accessor"},
                     "variants": {"a.h": [{"literal": "poly", "status": "unproven", "reason": "no theorem"}]}}
        ops = {k: dict(base) for k in ("a.f", "a.g", "a.h")}
        for k in ("a.f", "a.g", "a.h"):
            cert.apply_decisions(k, ops, decisions, {})
        # a trivial operation not on the list is unproven; an override and a variant are what they say
        self.assertEqual(ops["a.f"]["status"], "unproven")
        self.assertEqual((ops["a.g"]["status"], ops["a.g"]["missing"]), ("conditional", "assumes a model"))
        self.assertEqual((ops["a.h"]["status"], ops["a.h"]["note"]), ("trivial", "an accessor"))
        self.assertEqual(ops["a.h:poly"]["status"], "unproven")

    # the suggestions: property tested, checked by a certified row, in a file of their own
    def test_a_checked_suggestion_passes_and_is_listed(self):
        add_suggestion(self.root)
        self.assertEqual(cov.run(self.root, check=False), ([], []))
        self.assertEqual(self.check(), ([], []))
        page = (self.root / "docs/coverage/coracpp-algorithms.md").read_text()
        self.assertIn("| `coracpp/global/linprog` | property | `linprog.cpp` | `contSet/zonotope/plus` |", page)

    def test_a_suggestion_below_property_fails(self):
        add_suggestion(self.root)
        write(self.root, "tests/global/test_linprog.cpp",
              "// test_linprog - x\n// CORA.cpp: coracpp/global/linprog\nint main() {}\n")
        self.assert_fails("the suggestion `coracpp/global/linprog` is `ported`")

    def test_a_suggestion_without_a_certified_check_fails(self):
        # no check named, a row that is not oracle, an oracle row with nothing to prove, an unproven one, itself
        add_suggestion(self.root, checked_by=None)
        self.assert_fails("the suggestion `coracpp/global/linprog` names no `checked_by`")
        add_suggestion(self.root, checked_by="contSet/zonotope/center")
        self.assert_fails("is checked by `contSet/zonotope/center`, which is not certified (`todo`)")
        add_suggestion(self.root, theorems=False)
        self.assert_fails("is checked by `contSet/zonotope/plus`, which is not certified (`oracle`)")
        add_suggestion(self.root)
        certify(self.root, "unproven")
        self.assert_fails("is checked by `contSet/zonotope/plus`, which is not certified (`ported`)")
        # without certificates.json the row is `oracle` by its tag alone: no theorem is known
        add_suggestion(self.root)
        (self.root / "docs/coverage/certificates.json").unlink()
        self.assert_fails("is checked by `contSet/zonotope/plus`, which is not certified (`oracle`)")
        add_suggestion(self.root, checked_by="coracpp/global/linprog")
        self.assert_fails("is checked by `coracpp/global/linprog`, a suggestion itself")

    def test_a_suggestion_file_with_another_row_fails(self):
        add_suggestion(self.root)
        write(self.root, "src/global/linprog.cpp",
              LINPROG.replace("// CORA.cpp:", "// CORA: contSet/@zonotope/plus.m\n// CORA.cpp:"))
        self.assert_fails("src/global/linprog.cpp: is listed as a suggestion in docs/coverage/coracpp-algorithms.json "
                          "and carries `contSet/zonotope/plus`, which is none")
        # a file that carries none of the rows, and one that is gone
        add_suggestion(self.root, files=["src/sets/zonotope/plus.cpp"])
        self.assert_fails("src/sets/zonotope/plus.cpp: is listed as a suggestion in "
                          "docs/coverage/coracpp-algorithms.json and carries none of its rows")
        add_suggestion(self.root, files=["src/gone.cpp"])
        self.assert_fails("the suggestion file src/gone.cpp does not exist")
        # no reason
        add_suggestion(self.root, reason="")
        self.assert_fails("a suggestion has rows, files and a reason")

    def test_a_suggestion_that_affects_falsified_only_names_its_evaluation(self):
        write(self.root, "src/global/evaluate.cpp",
              "// evaluate - x\n//\n// CORA.cpp only: x\n\nbool Problem::confirm(int x);\n")
        evaluation = {"file": "src/global/evaluate.cpp", "function": "Problem::confirm"}
        falsified = {"checked_by": None, "affects": "falsified"}
        # no theorem is needed
        add_suggestion(self.root, **falsified, evaluation=evaluation)
        self.assertEqual(cov.run(self.root, check=False), ([], []))
        page = (self.root / "docs/coverage/coracpp-algorithms.md").read_text()
        self.assertIn("affects FALSIFIED only: `Problem::confirm` (`evaluate.cpp`)", page)
        # the evaluation is named, exists, and is no suggestion itself; no other verdict may be affected
        add_suggestion(self.root, **falsified)
        self.assert_fails("affects `falsified` and names no `evaluation`")
        add_suggestion(self.root, **falsified, evaluation={**evaluation, "function": "Problem::gone"})
        self.assert_fails("the evaluation `Problem::gone` is not in src/global/evaluate.cpp")
        write(self.root, "src/global/linprog.cpp", LINPROG + "bool Problem::confirm(int x);\n")
        add_suggestion(self.root, **falsified, evaluation={**evaluation, "file": "src/global/linprog.cpp"})
        self.assert_fails("or is a suggestion itself")
        add_suggestion(self.root, checked_by=None, affects="verified", evaluation=evaluation)
        self.assert_fails("`affects` is `falsified`, without `checked_by`")

    def test_a_missing_inventory_fails(self):
        (self.root / "docs/coverage/cora-inventory.json").unlink()
        # a missing inventory
        self.assert_fails("docs/coverage/cora-inventory.json: missing")


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

INVENTORY = {"cora_commit": "abc", "groups": {
    "contSet": {"zonotope": ["center", "plus"]}, "contDynamics": {}, "hybridDynamics": {},
    "nn": {}, "specification": {}, "others": {}}}

LEAN = {"coralean_commit": "def", "rows": {
    "contSet/zonotope/plus": {"status": "float", "decls": ["Zonotope.plus"]},
    "contSet/zonotope/center": {"status": "float", "decls": ["Zonotope.center"]}}}

SOURCE = "// plus - the sum\n//\n// Syntax: plus(Z, W)\n//\n// CORA: contSet/@zonotope/plus.m\n\nint x;\n"

CENTER = SOURCE.replace("plus", "center").replace("Z, W", "Z")

CPP_TEST = "// test_zonotope_plus - the sum\n//\n// CORA: contSet/@zonotope/plus.m\n\nint main() {}\n"

PY_TEST = '"""test_zonotope - the class"""\n# CORA: contSet/@zonotope/plus.m\n'

ORACLE_TEST = ("// test_lean_plus - against CORALean\n//\n// ORACLE: contSet/@zonotope/plus.m\n"
               '\n#include "oracle_testing.h"\n\nint main() { if (!test::oracle::available()) return 0; }\n')


def write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


LINPROG = "// linprog - x\n//\n// CORA.cpp: coracpp/global/linprog\n\nint y;\n"


def add_ledger(root):
    """The ledger of CORA.cpp's algorithms: one row, one excluded kind."""
    write(root, "docs/coverage/coracpp-algorithms.json", json.dumps({
        "rows": {"coracpp/global/linprog": {"description": "a solver", "cora": []}},
        "excluded": [{"kind": "threads", "reason": "no algorithm", "paths": ["src/global/threads.cpp"]}]}))
    write(root, "src/global/threads.cpp", "// threads - x\n//\n// CORA.cpp only: no CORA counterpart\n\nint z;\n")


def add_suggestion(root, theorems=True, **fields):
    """The ledger with its row as a suggestion that the certified row plus checks, property tested; `fields` replace
    the entry's (None: left out)."""
    add_ledger(root)
    if not (root / "src/global/linprog.cpp").is_file():
        write(root, "src/global/linprog.cpp", LINPROG)
    write(root, "tests/global/test_linprog.cpp",
          "// test_linprog - x\n// PROPERTY: coracpp/global/linprog\nRng rng(4);\n")
    certify(root, "proven")
    certificates = json.loads((root / "docs/coverage/certificates.json").read_text())
    proofs = [{"name": "plus_outer", "states": "x"}] if theorems else []
    certificates["operations"]["zonotope.plus"]["theorems"] = proofs
    write(root, "docs/coverage/certificates.json", json.dumps(certificates))
    # the entry, with the fields of the case
    entry = {"rows": ["coracpp/global/linprog"], "files": ["src/global/linprog.cpp"], "reason": "checked",
             "checked_by": "contSet/zonotope/plus", **fields}
    ledger = json.loads((root / "docs/coverage/coracpp-algorithms.json").read_text())
    ledger["suggestions"] = [{k: v for k, v in entry.items() if v is not None}]
    write(root, "docs/coverage/coracpp-algorithms.json", json.dumps(ledger))


def certify(root, status, test="tests/global/oracle/test_lean_plus.cpp"):
    """The certificates of the fake tree: the oracle test's one operation, with the given status."""
    write(root, "docs/coverage/certificates.json", json.dumps({
        "operations": {"zonotope.plus": {"status": status}},
        "tests": {test: {"ops": ["zonotope.plus"], "certified": status == "proven",
                         "rows": {"contSet/zonotope/plus": {"ops": ["zonotope.plus"],
                                                            "certified": status == "proven"}}}}}))


def make_tree(root, lean=True):
    """The fake tree of one tagged operation, with its tables generated."""
    write(root, "docs/coverage/cora-inventory.json", json.dumps(INVENTORY))
    if lean:
        write(root, "docs/coverage/coralean-status.json", json.dumps(LEAN))
    write(root, "src/sets/zonotope/plus.cpp", SOURCE)
    write(root, "tests/sets/zonotope/test_zonotope_plus.cpp", CPP_TEST)
    write(root, "tests/python/test_zonotope.py", PY_TEST)
    write(root, "tests/global/oracle/test_lean_plus.cpp", ORACLE_TEST)
    problems, _ = cov.run(root, check=False)
    assert not problems, problems


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
