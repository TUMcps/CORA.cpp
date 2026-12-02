"""test_layout - the layout rules of scripts/ci/layout.py: what they accept and what they refuse

Syntax:
          python tests/global/test_layout.py

Checks:
          on small fake files: a file in the layout passes; each of the docstring, author block,
          marker, comment and doc limits fails with a message that says what to do; a waiver
          with a reason excuses its lines and one without does not.

Exit code:
          0 if all pass.
"""

# Authors:       Claude Sonnet 5.5
# Written:       06-November-2026
# Last update:   01-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import sys
import tempfile
import unittest
from pathlib import Path


class Accepts(unittest.TestCase):
    def test_a_file_in_the_layout_passes(self):
        self.assertEqual(check(CPP_TEST), [])
        self.assertEqual(check(PY_MODULE, "plus.py"), [])


class Docstring(unittest.TestCase):
    def fails(self, text, message, name="test_plus.cpp"):
        found = check(text, name)
        self.assertTrue(any(message in issue for issue in found), found)

    def test_the_first_line_names_the_file(self):
        self.fails(CPP_TEST.replace("test_plus - the sum", "the sum"), "should start with 'test_plus - ")

    def test_a_long_description_fails(self):
        prose = "".join(f"// line {k}\n" for k in range(13))
        self.fails(CPP_TEST.replace("//\n// Syntax:", f"//\n{prose}//\n// Syntax:", 1), "lines of prose")

    def test_an_entry_is_one_line(self):
        self.fails(CPP_TEST.replace("//           W - another", "//           W - another\n//           and more"),
                   "one line per entry")

    def test_two_entries_on_a_line_fail(self):
        self.fails(CPP_TEST.replace("Z - a set\n//           W - another", "Z - a set;  W - another"),
                   "two entries on one line")

    def test_a_syntax_form_is_one_line(self):
        # a syntax form is one line
        self.fails(CPP_TEST.replace("plus(Z, W)", "plus(Z,\n//           W)"), "one line per entry")

    # the author block: its fields, its dates and the names of the reviews
    def test_the_author_block_is_required_and_formatted(self):
        self.fails(CPP_TEST.replace(AUTHORS, ""), "should follow the docstring")
        self.fails(CPP_TEST.replace("Claude Sonnet 5.5", "Sonnet"), "lists the models")
# the dates and the names of the reviews
        self.fails(CPP_TEST.replace("05-November-2026", "5 Nov 2026"), "'Written:' is a DD-Month-YYYY date")
        self.fails(CPP_TEST.replace("Last update:   ---", "Last update:   04-November-2026"), "earlier than")
        self.fails(CPP_TEST.replace("Reviewed:      ---", "Reviewed:      06-November-2026 (Claude Opus 5)"),
                   "records human reviews")
        self.fails(CPP_TEST.replace("Authors:       ", "Authors: "), "aligned to column 15")

    def test_a_ported_file_names_the_cora_authors(self):
        self.fails(CPP_TEST.replace("// CORA authors: Mark Wetzlinger\n", ""), "'CORA authors:'")

# the Python header has its blocks below the docstring
    def test_python_has_the_block_under_the_docstring(self):
        self.fails(PY_MODULE.replace("# Authors:       Claude Sonnet 5.5\n", ""), "author block", "plus.py")

    def test_a_label_stands_on_its_own_line(self):
        self.fails(CPP_TEST.replace("// Syntax:\n//           plus(Z, W)", "// Syntax:   plus(Z, W)"),
                   "on its own line")
        self.fails(CPP_TEST.replace("//           W - another", "//         W - another"), "indented by 10")

# the sections and the blocks of the header are apart
    def test_the_sections_are_separated(self):
        self.fails(CPP_TEST.replace("//           plus(Z, W)\n//\n// Inputs", "//           plus(Z, W)\n// Inputs"),
                   "empty line separates")
        self.fails(CPP_TEST.replace("// Inputs:\n", "//\n// Inputs:\n"), "two empty lines in a row")

    def test_the_blocks_are_separated_and_ordered(self):
        self.fails(CPP_TEST.replace("//           W - another\n\n// Authors", "//           W - another\n// Authors"),
                   "should follow the docstring")
        self.fails(CPP_TEST.replace("\n\n// CORA authors", "\n\n\n// CORA authors"), "one empty line separates")
        # only the CORA tags stand in the CORA block, and nothing else under the header
        tag = "// CORA: contSet/@zonotope/plus.m\n"
        self.fails(CPP_TEST.replace(tag, tag + "// Foo: x\n"),
                   "CORA block holds only")
        self.fails(CPP_TEST.replace(f"\n\n{BEGIN}", f"\n\n// a stray comment\n\n{BEGIN}"),
                   "comment block under the header")

    def test_the_tags_belong_below_the_docstring(self):
        self.fails(CPP_TEST.replace("//           W - another\n", "//           W - another\n//\n// CORA: a/b.m\n"),
                   "belongs below the docstring")


class Markers(unittest.TestCase):
    def fails(self, text, message, name="test_plus.cpp"):
        found = check(text, name)
        self.assertTrue(any(message in issue for issue in found), found)

    def test_every_marker_is_required(self):
        self.fails(CPP_TEST.replace(BEGIN, ""), "exactly one BEGIN")
        self.fails(CPP_TEST.replace(END, ""), "exactly one END")
        # exactly one MAIN
        self.fails(CPP_TEST.replace(MAIN, ""), "exactly one MAIN")

    def test_auxiliary_code_needs_its_marker(self):
        self.fails(CPP_TEST.replace(AUX + "\n\n", ""), "needs the AUXILIARY marker")

    def test_an_empty_auxiliary_section_is_refused(self):
        self.fails(CPP_TEST.replace("namespace {\n// a helper\nvoid helper() {}\n} // namespace\n\n", "")
                   .replace("    helper();\n", ""), "without auxiliary code")

    def test_main_stands_above_main(self):
        self.fails(CPP_TEST.replace("int main", "int other;\nint main"), "between MAIN and `int main`")

    def test_main_has_two_empty_lines_above(self):
        self.fails(CPP_TEST.replace(f"\n\n\n{MAIN}", f"\n\n{MAIN}"), "two empty lines")

    def test_code_above_begin_fails(self):
        self.fails(CPP_TEST.replace(f"\n\n{BEGIN}", f"\n\nint x;\n\n{BEGIN}"), "code above BEGIN")

    def test_the_includes_stand_below_begin(self):
        include = f'{BEGIN}\n\n#include "testing.h"\n'
        self.assertEqual(check(CPP_TEST.replace(include, include + "#include <vector>\nusing namespace std;\n")), [])

    def test_a_header_has_no_main(self):
        header = f"// plus - the sum\n\n{AUTHORS}\n#pragma once\n\n{BEGIN}\n\nint x;\n\n{END}\n"
        self.assertEqual(check(header, "plus.h"), [])
        self.fails(header.replace(f"int x;\n\n{END}", f"\n\n{MAIN}\n\nint x;\n\n{END}"), "unexpected MAIN", "plus.h")

    def test_python_has_the_operation_first_and_no_main(self):
        # the imports, the operation, the helpers under AUXILIARY, no MAIN marker
        self.fails(PY_MODULE.replace(f"\n\n\n{PY_AUX}", f"\n\n\n{PY_MAIN}\n\n\n{PY_AUX}"), "unexpected MAIN", "plus.py")
        # the operation comes first, so an AUXILIARY marker right under the imports is refused
        self.fails(PY_MODULE.replace("import os\n\n\ndef plus", f"import os\n\n\n{PY_AUX}\n\ndef plus"),
                   "after the imports", "plus.py")
        # AUXILIARY has two empty lines above it, and code below it
        self.fails(PY_MODULE.replace(f"\n\n\n{PY_AUX}", f"\n\n{PY_AUX}"), "two empty lines", "plus.py")
        self.fails(PY_MODULE.replace("def helper(a):\n    # the helper\n    return a\n", ""),
                   "without auxiliary code", "plus.py")

    # a file without helpers has no AUXILIARY marker
    def test_python_without_helpers_has_no_auxiliary_marker(self):
        alone = PY_MODULE.replace(f"{PY_AUX}\n\ndef helper(a):\n    # the helper\n    return a\n\n", "")
        self.assertEqual(check(alone.replace("helper(a)", "a"), "plus.py"), [])


class PerFunctionFiles(unittest.TestCase):
    # basic.cpp: no author block in the docstring, a banner and an author block per function
    def fails(self, text, message):
        found = check(text, "src/cont_set/zonotope/basic.cpp")
        self.assertTrue(any(message in issue for issue in found), found)

    def test_a_basic_file_passes(self):
        self.assertEqual(check(BASIC, "src/cont_set/zonotope/basic.cpp"), [])

    def test_the_docstring_has_no_author_block(self):
        self.fails(BASIC.replace("\n// CORA authors", f"\n{AUTHORS}\n// CORA authors", 1), "has no author block")

    def test_a_function_needs_banner_and_block(self):
        self.fails(BASIC.replace(layout.banner("elem_shape") + "\n", ""), "starts with its banner line")
        banner = layout.banner("elem_shape")
        self.fails(BASIC.replace(banner, banner[:-4] + " //"), "the banner reads")
        self.fails(BASIC.replace("// Reviewed:      ---\n\n// the", "\n// the"), "author block")

    # a function of a basic.cpp is small: a few statements, a loop one more
    def test_a_function_is_small(self):
        many = "".join(f"    a{k} = {k};\n" for k in range(6))
        self.fails(BASIC.replace("    return c_.shape();\n", many + "    return c_.shape();\n"), "no small function")
        # a loop counts as a statement more: four statements and a loop are too many
        loop = "    for (int i = 0; i < 3; ++i) s += i;\n" + "    a = 1;\n" * 4
        self.fails(BASIC.replace("    return c_.shape();\n", loop + "    return c_.shape();\n"), "no small function")

    def test_two_functions_under_one_banner_fail(self):
        self.fails(BASIC.replace("}\n\n\n" + layout.banner("batch_shape"), "}\nint other() { return 1; }\n\n\n"
                                 + layout.banner("batch_shape")), "function definitions under its banner")

    # the functions stand two empty lines apart
    def test_two_empty_lines_above_a_banner(self):
        self.fails(BASIC.replace("}\n\n\n" + layout.banner("batch_shape"), "}\n\n" + layout.banner("batch_shape")),
                   "two empty lines")


class Imports(unittest.TestCase):
    def test_examples_use_from_cora_import(self):
        text = PY_MODULE.replace("import os", "import cora")
        text = text.replace("plus - the sum", "example_plus - the sum")
        found = check(text, "examples/python/example_plus.py")
        self.assertTrue(any("from cora import" in issue for issue in found), found)
        self.assertEqual(check(text.replace("import cora", "from cora import eye"),
                               "examples/python/example_plus.py"), [])

    def test_tests_and_library_use_import_cora(self):
        text = PY_MODULE.replace("import os", "from cora import eye")
        for name in ("tests/python/plus.py", "src/global/python/cora/plus.py", "scripts/plus.py"):
            found = check(text, name)
            self.assertTrue(any("import cora" in issue for issue in found), found)
        self.assertEqual(check(PY_MODULE.replace("import os", "import cora"), "tests/python/plus.py"), [])


# the guard and the call of the input checks
class InputChecks(unittest.TestCase):
    GOOD = ("    // check inputs\n    InputChecks checks;\n    if (checks.on()) aux_check_inputs(x);\n\n"
            "    helper();\n")

    def with_body(self, body):
        return CPP_TEST.replace("    helper();\n", body, 1)

    def fails(self, body, message):
        found = check(self.with_body(body))
        self.assertTrue(any(message in issue for issue in found), found)

    def test_the_guard_and_its_call_pass(self):
        self.assertEqual(check(self.with_body(self.GOOD)), [])

    def test_no_late_checks(self):
        # all inputs are checked in the one call under the guard, also what needs an intermediate result
        late = ("    // check inputs\n    InputChecks checks;\n\n    helper();\n"
                "    if (checks.on()) aux_check_late(x);\n")
        self.fails(late, "a late input check")
        self.fails(self.GOOD + "    if (checks.on()) aux_check_late(x);\n", "a late input check")

    def test_the_comment_stands_above_the_guard(self):
        self.fails(self.GOOD.replace("    // check inputs\n", ""), "stands under the line")

    def test_the_guard_is_followed_by_the_call(self):
        bad = self.GOOD.replace("    if (checks.on()) aux_check_inputs(x);\n\n", "    helper();\n")
        self.fails(bad, "is followed by")

    def test_no_markers(self):
        self.fails(self.GOOD.replace("InputChecks checks;", "InputChecks checks; // ---"), "no markers")
        self.fails(self.GOOD + "    // end of input checks ---\n", "no markers")

    def test_checks_on_stands_in_a_call_only(self):
        self.fails(self.GOOD + "    if (checks.on()) { helper(); }\n", "stands in the call")


def steps(k):
    """A body of k steps, each with its numbered comment."""
    return "".join(f"    // {i}. step {i}\n    a();\n" for i in range(1, k + 1))


# the comment above a step of a main function
STEP = "    // 1. the steps\n"


# the statement limit and the numbered steps of a main function
class MainSteps(unittest.TestCase):
    # a main function of a fake file under src/
    PATH = "src/cont_set/zonotope/plus.cpp"

    @staticmethod
    def file(body, head="Zonotope Zonotope::plus(const Zonotope &Z) const {"):
        return (f"// plus - the sum\n\n{BEGIN}\n\nnamespace cora {{\n\n{AUX}\n\n{MAIN}\n\n{head}\n{body}}}\n\n"
                f"}} // namespace cora\n\n{END}\n")

    def issues(self, body, **kw):
        # the issues of the function with the given body; owed= replaces the owed list
        owed, comments = kw.get("owed", {}), kw.get("comments", {})
        # the owed lists are replaced for the check, then restored
        old, layout.owed_main_functions = layout.owed_main_functions, lambda: owed
        old_comments, layout.owed_step_comments = layout.owed_step_comments, lambda: comments
        try:
            issues = []
            head = kw.get("head", "Zonotope Zonotope::plus(const Zonotope &Z) const {")
            layout.check_main_steps(self.PATH, self.file(body, head).split("\n"), issues)
            return issues
        finally:
            layout.owed_main_functions = old
            layout.owed_step_comments = old_comments

    def test_ten_statements_pass_and_eleven_fail(self):
        self.assertEqual(self.issues(steps(10)), [])
        self.assertTrue(any("at most 10" in i for i in self.issues(steps(11))))

    # a loop counts its header once and every statement of its body
    def test_a_loop_counts_its_body(self):
        body = STEP + "    for (int i = 0; i < n; ++i) {\n" + "        a();\n" * 10 + "    }\n"
        self.assertTrue(any("11 statements" in i for i in self.issues(body)))

    def test_the_input_check_block_is_not_counted(self):
        guard = "    // check inputs\n    InputChecks checks;\n    if (checks.on()) aux_check_inputs(x);\n\n"
        self.assertEqual(self.issues(guard + steps(10)), [])

    def test_a_waiver_with_a_reason_excuses_a_function(self):
        body = steps(11)
        head = "// NOLINT(length): a tight loop\nZonotope Zonotope::plus(const Zonotope &Z) const {"
        self.assertEqual(self.issues(body, head=head), [])

    def test_an_owed_function_may_not_grow_and_leaves_when_small(self):
        owed = {(self.PATH, "Zonotope::plus"): 12}
        self.assertEqual(self.issues(steps(12), owed=owed), [])
        self.assertTrue(any("may not grow" in i for i in self.issues(steps(13), owed=owed)))
        self.assertTrue(any("remove it from" in i for i in self.issues(steps(10), owed=owed)))

    # the files outside the rule
    def test_private_and_basic_files_are_out_of_scope(self):
        for path in ("src/cont_set/zonotope/private/priv_x.cpp", "src/cont_set/zonotope/basic.cpp", "tests/x.cpp"):
            issues = []
            layout.check_main_steps(path, self.file("    a();\n" * 30).split("\n"), issues)
            self.assertEqual(issues, [])

    def test_the_step_numbers_run_in_order(self):
        good = "    // 1. a\n    a();\n\n    // 2.a b\n    b();\n    // 2.b c\n    c();\n\n    // 3. d\n    d();\n"
        self.assertEqual(self.issues(good), [])
        self.assertTrue(any("step numbers" in i for i in self.issues(good.replace("// 3.", "// 4."))))
        self.assertTrue(any("step numbers" in i for i in self.issues(good.replace("2.b", "2.c"))))

    def test_fix_renumbers_the_steps(self):
        body = "    // 1. a\n    a();\n\n    // 3. b\n    b();\n\n    // 3.a c\n    c();\n    // 3.b d\n    d();\n"
        fixed = main_steps.renumber(self.file(body).split("\n"))
        found = [x.strip() for x in fixed if x.startswith("    // ")]
        self.assertEqual(found, ["// 1. a", "// 2. b", "// 3.a c", "// 3.b d"])

    def test_every_statement_is_a_step_with_a_numbered_comment(self):
        good = "    // 1. a\n    a();\n\n    // 2. b\n    b();\n"
        self.assertEqual(self.issues(good), [])
        self.assertEqual(self.issues("    // 1. the sum\n    return a();\n"), [])
        # a statement without a comment, a one-statement body, an unnumbered comment, two statements in one step
        for body in (good + "\n    c();\n", "    return a();\n", "    // the sum\n    return a();\n",
                     "    // 1. a and b\n    a();\n    b();\n"):
            self.assertTrue(any("numbered comment" in i for i in self.issues(body)), body)
        # the input checks are not steps
        guard = "    // check inputs\n    InputChecks checks;\n    if (checks.on()) aux_check_inputs(x);\n\n"
        self.assertEqual(self.issues(guard + "    // 1. a\n    return a();\n"), [])

    def test_an_owed_function_may_not_lose_comments_and_leaves_when_done(self):
        comments = {(self.PATH, "Zonotope::plus"): 1}
        self.assertEqual(self.issues("    a();\n\n    // 1. b\n    b();\n", comments=comments), [])
        self.assertTrue(any("may not grow" in i for i in self.issues("    a();\n\n    b();\n", comments=comments)))
        self.assertTrue(any("remove it from" in i for i in self.issues("    // 1. a\n    a();\n", comments=comments)))


# the comment rules
class Comments(unittest.TestCase):
    def fails(self, text, message, name="test_plus.cpp"):
        found = check(text, name)
        self.assertTrue(any(message in issue for issue in found), found)

    def test_a_run_of_code_needs_a_comment(self):
        def with_statements(count):
            return CPP_TEST.replace("    helper();\n", "".join(f"    x{k} = {k};\n" for k in range(count)))

        self.fails(with_statements(18), "without a comment")
        self.assertEqual(check(with_statements(17)), [])

    def test_a_block_comment_is_one_line(self):
        self.fails(CPP_TEST.replace("    helper();", "    // first\n    // second\n    helper();"), "block comment")

    def test_a_doc_comment_has_three_lines(self):
        self.fails(CPP_TEST.replace("void helper", "/// a\n/// b\n/// c\n/// d\nvoid helper"), "doc comment of 4")

    def test_python_docstrings_have_three_lines(self):
        docstring = '    """a\n    b\n    c\n    d"""\n'
        self.fails(PY_MODULE.replace("    # the sum\n", docstring), "docstring of 4", "plus.py")


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import layout  # noqa: E402
import main_steps  # noqa: E402


# shell, CMake and .def files
SH = ("#!/usr/bin/env bash\n# run - runs a thing\n\n# Authors:       Claude Sonnet 5.5\n"
      "# Written:       01-October-2026\n# Last update:   ---\n# Reviewed:      ---\n\n"
      + layout.marker("BEGIN", "py") + "\n\nset -e\necho hi\n\n" + layout.marker("END", "py") + "\n")


class References(unittest.TestCase):
    ENTRY = '//\n// References:\n//    [1] A. Author. "A title", Venue 2020.\n//        and a second line.\n'

    def setUp(self):
        # the fake file with a block of one entry of two lines
        self.WITH = CPP_TEST.replace("//           W - another\n", "//           W - another\n" + self.ENTRY, 1)
        # under src/ its main is a main function: a comment above the step
        self.WITH = self.WITH.replace("int main() {\n    helper();",
                                      "int main() {\n    // 1. run the helper\n    helper();\n    // 2. done")

    def fails(self, text, message, name="test_plus.cpp"):
        found = check(text, name)
        self.assertTrue(any(message in issue for issue in found), found)

    def test_a_block_after_the_entries_passes(self):
        self.assertEqual(check(self.WITH), [])
        none = CPP_TEST.replace("//           W - another\n",
                                "//           W - another\n//\n// References: none (CORA cites only a thesis)\n", 1)
        self.assertEqual(check(none), [])

    def test_numbers_and_length_are_checked(self):
        # a wrong number, a fourth line and a continuation that is not indented
        self.fails(self.WITH.replace("[1]", "[2]"), "numbered [1], [2]")
        self.fails(self.WITH.replace("//        and a second line.\n", "//        a\n//        b\n//        c\n"),
                   "at most 3 lines")
        self.fails(self.WITH.replace("//        and", "//      and"), "an entry reads")

    def test_a_block_without_entries_says_why(self):
        self.fails(self.WITH.replace(self.ENTRY.split("\n", 2)[2], ""), "no entries")

    def test_a_file_whose_cora_original_cites_papers_cites_them(self):
        # a one-line list stands for CORA's: the zonotope's plus cites papers
        saved = layout.CORA_REFERENCES
        with tempfile.TemporaryDirectory() as folder:
            listing = Path(folder) / "list.txt"
            listing.write_text("contSet/@zonotope/plus.m\n")
            layout.CORA_REFERENCES = str(listing)
            try:
                self.fails(CPP_TEST, "CORA file cites papers", "src/cont_set/zonotope/test_plus.cpp")
                self.assertEqual(check(self.WITH, "src/cont_set/zonotope/test_plus.cpp"), [])
                self.assertEqual(check(CPP_TEST, "tests/cont_set/zonotope/test_plus.cpp"), [])
            finally:
                layout.CORA_REFERENCES = saved


class PythonLoadTimeHelpers(unittest.TestCase):
    def test_a_helper_the_operation_needs_at_load_time_stands_above_it(self):
        helper = "def helper(a):\n    # the helper\n    return a\n\n"
        text = PY_MODULE.replace("import os\n\n\ndef plus", f"import os\n\n\n{helper}\ndef plus")
        text = text.replace(f"{PY_AUX}\n\n{helper}", "")
        self.assertEqual(check(text, "plus.py"), [])


class OtherFiles(unittest.TestCase):
    # the problems of a file, one of which must contain the message
    def fails(self, text, message, name="scripts/run.sh"):
        found = layout.check_other_file(name, text.split("\n"))
        self.assertTrue(any(message in issue for issue in found), found)

    def test_a_file_in_the_layout_passes(self):
        self.assertEqual(layout.check_other_file("scripts/run.sh", SH.split("\n")), [])
        cmake = SH.replace("#!/usr/bin/env bash\n", "").replace("run - runs", "run - sets")
        self.assertEqual(layout.check_other_file("scripts/cmake/run.cmake", cmake.split("\n")), [])
        # CMakeLists.txt is named by its stem
        text = cmake.replace("run - sets", "CMakeLists - sets")
        self.assertEqual(layout.check_other_file("CMakeLists.txt", text.split("\n")), [])

    def test_the_docstring_and_the_author_block(self):
        self.fails(SH.replace("# run - runs a thing", "# runs a thing"), "should start with 'run - ")
        self.fails(SH.replace("# Authors:       Claude Sonnet 5.5\n", ""), "author block")

    # the markers: one END, no code above BEGIN
    def test_the_markers(self):
        self.fails(SH.replace(layout.marker("END", "py") + "\n", ""), "exactly one END")
        self.fails(SH.replace("\n\n" + layout.marker("BEGIN", "py"), "\nset -u\n\n" + layout.marker("BEGIN", "py")),
                   "code above BEGIN CODE")

    def test_a_run_of_code_needs_a_comment(self):
        many = "".join(f"echo {k}\n" for k in range(21))
        self.fails(SH.replace("echo hi\n", many), "without a comment")
        self.assertEqual(layout.check_other_file("scripts/run.sh", SH.replace(
            "echo hi\n", many.replace("echo 10\n", "# half\necho 10\n")).split("\n")), [])

    # the rows of a table are its content
    def test_a_def_table_has_no_density_rule(self):
        rows = "".join(f"ROW({k})\n" for k in range(40))
        text = ("// t - a table\n\n// Authors:       Claude Sonnet 5.5\n// Written:       01-October-2026\n"
                "// Last update:   ---\n// Reviewed:      ---\n\n" + layout.marker("BEGIN", "cpp") + "\n\n" + rows
                + "\n" + layout.marker("END", "cpp") + "\n")
        self.assertEqual(layout.check_other_file("include/t.def", text.split("\n")), [])


class Waivers(unittest.TestCase):
    def test_a_waiver_needs_a_reason(self):
        # waivers need reasons
        lines = ["a  // NOLINT(backend): why", "b  // NOLINT(backend)", "// NOLINTNEXTLINE(naming): why", "c",
                 "// NOLINTBEGIN(clones,backend): why", "d", "// NOLINTEND(clones,backend)", "e"]
        self.assertEqual(layout.waived(lines, "backend"), {0, 4, 5, 6})
        self.assertEqual(layout.waived(lines, "naming"), {3})


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

AUTHORS = ("// Authors:       Claude Sonnet 5.5\n// Written:       05-November-2026\n"
           "// Last update:   ---\n// Reviewed:      ---\n")

BEGIN, AUX, MAIN, END = (layout.marker(n) for n in ("BEGIN", "AUXILIARY", "MAIN", "END"))
PY_BEGIN, PY_AUX, PY_MAIN, PY_END = (layout.marker(n, "py") for n in ("BEGIN", "AUXILIARY", "MAIN", "END"))

# a small C++ test file and a Python module, both in the layout
CPP_TEST = (f"// test_plus - the sum\n//\n// Syntax:\n//           plus(Z, W)\n//\n// Inputs:\n//           Z - a set\n"
            f"//           W - another\n\n{AUTHORS}\n// CORA authors: Mark Wetzlinger\n"
            f"// CORA: contSet/@zonotope/plus.m\n\n"
            f'{BEGIN}\n\n#include "testing.h"\n\n{AUX}\n\nnamespace {{\n// a helper\nvoid helper() {{}}\n'
            f"}} // namespace\n\n\n{MAIN}\n\nint main() {{\n    helper();\n    return 0;\n}}\n\n{END}\n")

PY_MODULE = ('"""plus - the sum\n"""\n\n# Authors:       Claude Sonnet 5.5\n# Written:       05-November-2026\n'
             '# Last update:   06-November-2026\n# Reviewed:      06-November-2026 (Tobias Ladner)\n\n'
             f"{PY_BEGIN}\n\nimport os\n\n\ndef plus(a, b):\n    # the sum\n    return helper(a) + b\n\n\n"
             f"{PY_AUX}\n\ndef helper(a):\n    # the helper\n    return a\n\n{PY_END}\n")


FIELDS = ("// Authors:       Claude Opus 5.5\n// Written:       02-November-2026\n// Last update:   ---\n"
          "// Reviewed:      ---\n")

BASIC = (f"// basic - the small functions of a zonotope\n\n// CORA authors: Matthias Althoff\n"
         f"// CORA: contSet/@zonotope/dim.m\n\n{BEGIN}\n\n#include \"x.h\"\n\nnamespace cora {{\n\n\n{MAIN}\n\n"
         f"{layout.banner('elem_shape')}\n{FIELDS}\n// the element dims\nShape Zonotope::elem_shape() const {{\n"
         f"    return c_.shape();\n}}\n\n\n{layout.banner('batch_shape')}\n{FIELDS}\n// the batch dims\n"
         f"Shape Zonotope::batch_shape() const {{ return c_.shape(); }}\n\n}} // namespace cora\n\n{END}\n")


def check(text, name="test_plus.cpp"):
    return layout.check_file(name, text.split("\n"))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
