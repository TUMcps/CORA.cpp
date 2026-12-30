"""test_certificates - the strict rule of scripts/coverage/certificates.py: what it certifies, flags and fails

Syntax:
          python tests/global/test_certificates.py

Checks:
          on a fake CORALean checkout (one handler, two definitions, their theorems) and a fake tree
          with one ORACLE test: a definition with its theorem is proven; a planted missing theorem, a
          dtype branch in the handler and a rounding probe in the definition leave the operation
          undecided with a problem; an override must name a theorem about the definition, answer the
          flags, raise no stale one and be needed; a decision about an untested operation fails; a call
          without a method runs the default variant of the decisions; an arm on the class and the op is
          read, and a test without any operation is a problem and certifies no row; a method of the client's
          name on a CORA.cpp object is not a call of the operation.

Exit code:
          0 if all pass.
"""

# Authors:       Claude Sonnet 5.6
# Written:       21-December-2026
# Last update:   24-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "scripts" / "coverage"))

import certificates as cert  # noqa: E402


# the inventory of the fake tree: `zonotope.plus`, whose definition and theorem each test plants
class Strict(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.lean, self.repo = Path(self.dir.name) / "lean", Path(self.dir.name) / "repo"
        self.plant()

    def tearDown(self):
        self.dir.cleanup()

    # the fake checkout and tree, one part replaced
    def plant(self, definition=None, theorem=None, arm=None, decisions=None):
        definition, theorem, arm = definition or DEFINITION, theorem or THEOREM, arm or ARM
        write(self.lean, "src/CORALean/Zonotope.lean", HEAD + definition + theorem + "end CORALean.Float\n")
        write(self.lean, "src/CORALean/Examples/Oracle/Ops/ZonotopeOps.lean", HANDLERS.replace("ARM", arm))
        write(self.repo, "docs/coverage/certificates-decisions.json", json.dumps(decisions or {}))
        write(self.repo, "docs/coverage/cora-inventory.json", json.dumps(INVENTORY))
        write(self.repo, "docs/coverage/coracpp-algorithms.json", json.dumps({"rows": {}, "excluded": []}))
        write(self.repo, "tests/global/oracle/test_lean_plus.cpp", ORACLE_TEST)

    def run_on(self, **kwargs):
        self.plant(**kwargs)
        data, problems = cert.generate(self.lean, self.repo)
        return data["operations"]["zonotope.plus"], problems

    def assert_problem(self, text, problems):
        self.assertTrue(any(text in p for p in problems), f"{text!r} not in {problems}")

    # the override the tests vary
    def override(self, **kwargs):
        entry = {"status": "proven", "reason": "r", "lean": ["Float.Zonotope.plus"],
                 "theorems": ["Float.Zonotope.plus_outer"], **kwargs}
        return {"overrides": {"zonotope.plus": entry}}

    # the clean tree, then each planted defect
    def test_a_definition_with_its_theorem_is_proven(self):
        op, problems = self.run_on()
        self.assertEqual((op["status"], problems), ("proven", []))

    # only an instance field proves it, or the theorem is about something else
    def test_a_planted_missing_theorem_is_caught(self):
        # only the anonymous field of an instance proves it
        op, problems = self.run_on(theorem=INSTANCE)
        self.assertEqual(op["status"], "unproven")
        self.assert_problem("no-theorem:Float.Zonotope.plus", problems)
        # an override cannot claim it without a named theorem about the definition
        op, problems = self.run_on(theorem=INSTANCE, decisions=self.override(theorems=[]))
        self.assertEqual(op["status"], "unproven")
        self.assert_problem("without a named theorem", problems)
        op, problems = self.run_on(theorem=THEOREM + OTHER, decisions=self.override(
            theorems=["Float.Zonotope.box_outer"]))
        self.assert_problem("no listed theorem mentions ['Float.Zonotope.plus']", problems)

    def test_a_planted_dtype_branch_is_caught(self):
        op, problems = self.run_on(arm=BRANCHING)
        self.assertEqual(op["status"], "unproven")
        self.assertIn("dtype:dops.guaranteed", op["missing"])
        self.assert_problem("zonotope.plus looks proven but", problems)
        # an override decides it, and has to name the branch it checked
        _, problems = self.run_on(arm=BRANCHING, decisions=self.override())
        self.assert_problem("does not answer ['dtype:dops.guaranteed']", problems)
        op, problems = self.run_on(arm=BRANCHING, decisions=self.override(flags=["dtype:dops.guaranteed"]))
        self.assertEqual((op["status"], problems), ("proven", []))

    # the rounding mode asked for inside the definition, and the decisions that no longer hold
    def test_a_planted_rounding_probe_is_caught(self):
        op, problems = self.run_on(definition=PROBING)
        self.assertEqual(op["status"], "unproven")
        self.assert_problem("probe:Float.Zonotope.plus", problems)

    def test_a_stale_redundant_or_unused_decision_fails(self):
        _, problems = self.run_on(decisions=self.override())
        self.assert_problem("no longer needed", problems)
        _, problems = self.run_on(decisions=self.override(flags=["dtype:dops.guaranteed"]))
        self.assert_problem("the script does not raise", problems)
        _, problems = self.run_on(decisions={"trivial": {"zonotope.center": "an accessor"}})
        self.assert_problem("`trivial` names `zonotope.center`, which no test calls", problems)

    # the extended kinds: named theorems as for `proven`, the kind with the row, not with the test
    def test_an_extended_certificate_is_a_kind_of_its_own(self):
        for status in ("reals", "one-sided", "constructor", "query"):
            decisions = self.override(status=status)
            decisions["row_limits"] = {"contSet/zonotope/plus": "true is proven"}
            op, problems = self.run_on(decisions=decisions)
            self.assertEqual((op["status"], problems), (status, []))
            data, _ = cert.generate(self.lean, self.repo)
            test = data["tests"]["tests/global/oracle/test_lean_plus.cpp"]
            row = test["rows"]["contSet/zonotope/plus"]
            self.assertEqual((test["certified"], row["certified"], row["kind"]), (True, True, status))
        # without the theorem it certifies nothing
        op, problems = self.run_on(decisions=self.override(status="reals", theorems=[]))
        self.assertEqual(op["status"], "unproven")
        self.assert_problem("without a named theorem", problems)
        # a query reads off stored data: nothing to prove, so no theorem is asked for
        op, problems = self.run_on(decisions=self.override(status="query", theorems=[]))
        self.assertEqual((op["status"], problems), ("query", []))
        # a one-sided verdict says which answer is proven
        _, problems = self.run_on(decisions=self.override(status="one-sided"))
        self.assert_problem("say in `row_limits`", problems)

    # a row whose parameters a handler computes without a theorem
    def test_a_row_the_decisions_exclude_is_not_certified(self):
        self.plant(decisions={"rows": {"contSet/zonotope/plus": "the handler folds inline"}})
        data, problems = cert.generate(self.lean, self.repo)
        test = data["tests"]["tests/global/oracle/test_lean_plus.cpp"]
        self.assertEqual((test["rows"]["contSet/zonotope/plus"]["certified"], problems), (False, []))
        # a limit needs a tagged row that is not excluded
        self.plant(decisions={"row_limits": {"contSet/zonotope/minus": "zonotopes only"}})
        self.assert_problem("`row_limits` names", cert.generate(self.lean, self.repo)[1])

    # a row of which only a half is proven, by an operation that is proven
    def test_a_row_takes_the_weaker_kind_of_the_decisions(self):
        row = "contSet/zonotope/plus"
        self.plant(decisions={"row_kinds": {row: "one-sided"}, "row_limits": {row: "the points lie in the set"}})
        data, problems = cert.generate(self.lean, self.repo)
        got = data["tests"]["tests/global/oracle/test_lean_plus.cpp"]["rows"][row]
        self.assertEqual((got["certified"], got["kind"], problems), (True, "one-sided", []))
        self.plant(decisions={"row_kinds": {row: "one-sided"}})
        self.assert_problem("say in `row_limits`", cert.generate(self.lean, self.repo)[1])
        self.plant(decisions={"row_kinds": {row: "rounded", "contSet/zonotope/minus": "reals"}})
        problems = cert.generate(self.lean, self.repo)[1]
        self.assert_problem(f"`row_kinds` names `{row}`", problems)
        self.assert_problem("`row_kinds` names `contSet/zonotope/minus`", problems)

    # an arm that matches the class and the op, and a test whose operation the script cannot read
    def test_a_doubled_decision_is_refused(self):
        # a merge leaves an entry twice, and JSON takes the last one
        self.plant()
        write(self.repo, "docs/coverage/certificates-decisions.json", '{"rows": {}, "rows": {}}')
        self.assert_problem("`rows` stands twice", cert.generate(self.lean, self.repo)[1])

    def test_a_test_without_an_operation_certifies_nothing(self):
        op, problems = self.run_on(arm='  | "zonotope", "plus" => some (reply (Zonotope.plus Z W))')
        self.assertEqual((op["status"], problems), ("proven", []))
        self.plant(arm='  | "other" => none')
        data, problems = cert.generate(self.lean, self.repo)
        row = data["tests"]["tests/global/oracle/test_lean_plus.cpp"]["rows"]["contSet/zonotope/plus"]
        self.assertFalse(row["certified"])
        self.assert_problem("no operation of the oracle found", problems)

    # the variant that a call without a method runs counts, also next to a call that names a proven one
    def test_a_default_call_does_not_inherit_the_operation(self):
        variants = {"zonotope.plus": [{"literal": "fast", "status": "unproven", "reason": "no theorem"},
                                      {"literal": "safe", "status": "proven", "reason": "r"}]}
        decisions = {"variants": variants, "defaults": {"zonotope.plus": "fast"}}
        name = "tests/global/oracle/test_lean_plus.cpp"
        # no method anywhere, a call without one next to a named one, then only named calls
        for calls, certified in (("Z.plus(W);", False), ('Z.plus(W); Z.plus(W, "safe");', False),
                                 ('Z.plus(W.scale(2), "safe");', True),
                                 ('lean::Zonotope(Z).plus(W); Z.plus(W, "safe");', True)):
            self.plant(decisions=decisions)
            write(self.repo, name, ORACLE_TEST + calls + "\n")
            data, problems = cert.generate(self.lean, self.repo)
            row = data["tests"][name]["rows"]["contSet/zonotope/plus"]
            self.assertEqual((row["certified"], problems), (certified, []), calls)
        # a decision with variants names its default, one of them or null
        self.plant(decisions={"variants": variants})
        self.assert_problem("no `defaults` entry", cert.generate(self.lean, self.repo)[1])
        self.plant(decisions={"variants": variants, "defaults": {"zonotope.plus": "slow"}})
        self.assert_problem("is none of its variants", cert.generate(self.lean, self.repo)[1])

    # only a call through the client counts, not a method of the same name of a CORA.cpp object
    def test_a_method_of_the_same_name_is_not_the_operation(self):
        write(self.repo, "src/global/oracle/zonotope.cpp", CLIENT)
        include = '#include "cora/global/oracle/zonotope.h"\n// ORACLE: contSet/@zonotope/plus.m\n'
        for body, counted in (("Zonotope Z; lean::Zonotope L(Z); check(Z.plus(Z), L);", False),
                              ("lean::Zonotope L(Z); check(Z, L.gather().plus(Z));", False),
                              ("lean::Zonotope L(Z); check(Z, L.plus(L));", True),
                              ("check(Z, lean::Zonotope(Z).plus(Z));", True),
                              ("const auto L = lean::Zonotope(Z); check(Z, L.scale(2).plus(L));", True),
                              ("{ lean::Zonotope Z(c); } Zonotope Z; Z.plus(Z); lean::Zonotope(Z);", False),
                              ('ask("zonotope.plus", {});', True)):
            self.plant()
            write(self.repo, "tests/global/oracle/test_lean_plus.cpp",
                  include + 'int main() { oracle::run("sum", check); ' + body + " }\n")
            data, _ = cert.generate(self.lean, self.repo)
            self.assertEqual("zonotope.plus" in data["operations"], counted, body)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

# the fake CORALean: the definition, its theorem and the variations of both
HEAD = "namespace CORALean.Float\n\n"

DEFINITION = "def Zonotope.plus (Z W : Zonotope) : Zonotope :=\n  add Z W\n\n"

PROBING = ("def Zonotope.plus (Z W : Zonotope) : Zonotope :=\n"
           "  if le (addUp one strictMargin) one then add Z W else widen (add Z W)\n\n")

THEOREM = "theorem Zonotope.plus_outer (Z W : Zonotope) : sum Z W ⊆ (Zonotope.plus Z W).toSet := by\n  simp\n\n"

OTHER = ("def Zonotope.box (Z : Zonotope) : Box :=\n  hull Z\n\n"
         "theorem Zonotope.box_outer (Z : Zonotope) : Z.toSet ⊆ (Zonotope.box Z).toSet := by\n  simp\n\n")

INSTANCE = ("instance : Plus Zonotope where\n  plus Z W := Zonotope.plus Z W\n"
            "  plus_outer Z W := by simp\n\n")

# the oracle's dispatch and the arm of `plus`
HANDLERS = """namespace CORALean.Oracle
open CORALean.Float

def handleClassOp (cls : String) : Option Resp :=
  match cls with
  | "zonotope" => handleZonotopeOp dops op req
  | _ => none

def handleZonotopeOp (dops : DtypeOps) (op : String) (req : Json) : Option Resp :=
  match op with
ARM
  | _ => none

end CORALean.Oracle
"""

ARM = '  | "plus" => some (reply (Zonotope.plus Z W))'

BRANCHING = ('  | "plus" => some (reply (if dops.guaranteed then Zonotope.plus Z W\n'
             '      else Zonotope.plus W Z))')

# the fake CORA.cpp tree
INVENTORY = {"cora_commit": "abc", "groups": {
    "contSet": {"zonotope": ["plus"]}, "contDynamics": {}, "hybridDynamics": {}, "nn": {},
    "specification": {}, "others": {}}}

ORACLE_TEST = ("// test_lean_plus - against CORALean\n//\n// ORACLE: contSet/@zonotope/plus.m\n"
               '\nint main() { test::oracle::run("zonotope.plus", check); }\n')


# the client's method of the operation
CLIENT = ("Zonotope Zonotope::plus(const Zonotope &S) const {\n"
          '    return ask("zonotope.plus", {{"Z", *this}, {"S", S}});\n}\n')


def write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
