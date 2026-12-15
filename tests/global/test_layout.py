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
# Last update:   11-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


class Accepts(unittest.TestCase):
    def test_a_file_in_the_layout_passes(self):
        self.assertEqual(check(CPP_TEST), [])
        self.assertEqual(check(PY_MODULE, "plus.py"), [])


class Namespaces(unittest.TestCase):
    """The namespace of a file is that of its folder (#435); a header has no `using namespace`."""

    def found(self, path, text):
        return layout.check_namespaces(path, text.split("\n"))

    # each folder gives its namespace
    def test_a_file_opens_the_namespace_of_its_folder(self):
        self.assertEqual(self.found("src/sets/zonotope/plus.cpp", "namespace cora::sets {\n}"), [])
        self.assertEqual(self.found("src/dynamics/linear_sys/reach.cpp", "namespace cora::dynamics {\n}"), [])
        self.assertEqual(self.found("include/cora/nn/rl/agent/agent.h", "namespace cora::nn::rl {\n}"), [])
        self.assertEqual(self.found("src/global/plot/plot.cpp", "namespace cora::plotting {\n}"), [])
        self.assertEqual(self.found("src/global/oracle/zonotope.cpp", "namespace cora::lean {\n}"), [])

    # cora alone is the namespace of the old tree
    def test_the_old_namespace_fails_in_a_module(self):
        found = self.found("src/sets/zonotope/plus.cpp", "namespace cora {\n}")
        self.assertTrue(any("a file opens the namespace of its folder" in issue for issue in found), found)

    def test_a_module_namespace_fails_in_the_global_folder(self):
        found = self.found("src/global/settings.cpp", "namespace cora::sets {\n}")
        self.assertTrue(any("namespace cora::sets in a file of cora" in issue for issue in found), found)

    # a block of forward declarations is the one exception
    def test_forward_declarations_of_another_module_may_stand_above(self):
        text = ("namespace cora::dynamics {\nclass LinearSys;\n} // namespace cora::dynamics\n\n"
                "namespace cora::sets {\n}")
        self.assertEqual(self.found("include/cora/sets/zonotope/zonotope.h", text), [])
        # anything but a forward declaration fails
        text = text.replace("class LinearSys;", "void f();")
        self.assertNotEqual(self.found("include/cora/sets/zonotope/zonotope.h", text), [])

    # a header must not use a namespace
    def test_a_header_has_no_using_namespace(self):
        # the namespaces of a test helper are written out
        found = self.found("tests/sets/testing.h", "using namespace cora;")
        self.assertTrue(any("in a header" in issue for issue in found), found)

    # a source lists its modules above the first namespace
    def test_using_stands_above_the_first_namespace_of_a_source(self):
        self.assertEqual(self.found("src/sets/zonotope/plus.cpp",
                                    "using namespace cora::dynamics;\n\nnamespace cora::sets {\n}"), [])
        # one below the namespace is too late
        found = self.found("src/sets/zonotope/plus.cpp",
                           "namespace cora::sets {\nusing namespace cora::dynamics;\n}")
        self.assertTrue(any("below the includes" in issue for issue in found), found)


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
        found = check(text, "src/sets/zonotope/basic.cpp")
        self.assertTrue(any(message in issue for issue in found), found)

    def test_a_basic_file_passes(self):
        self.assertEqual(check(BASIC, "src/sets/zonotope/basic.cpp"), [])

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
        self.assertEqual(check(text.replace("import cora", "from cora import Tensor"),
                               "examples/python/example_plus.py"), [])

    def test_the_vnncomp_scripts_use_import_cora(self):
        # the scripts of VNN-COMP are tools, not examples: `import cora` is right for them
        text = PY_MODULE.replace("import os", "import cora").replace("plus - the sum", "run_instance - the sum")
        self.assertEqual(check(text, "examples/vnncomp/run_instance.py"), [])
        found = check(text.replace("import cora", "from cora import Tensor"), "examples/vnncomp/run_instance.py")
        self.assertTrue(any("import cora" in issue for issue in found), found)

    def test_tests_and_library_use_import_cora(self):
        text = PY_MODULE.replace("import os", "from cora import Tensor")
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
        # a guard in the name of the caller's place is a guard too
        self.assertEqual(check(self.with_body(self.GOOD.replace("checks;", "checks(where);"))), [])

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


class DocstringRules(unittest.TestCase):
    """The docstring rules of scripts/ci/docstring_rules.py (#380, #433, #438, #454): what they accept and refuse."""

    # a docstring of the capsule's contains, in the form the rules ask for
    GOOD = ("// contains - whether a capsule contains points\n//\n// Syntax:\n"
            "//           res = C.contains(p);\n//           res = C.contains(p, method);\n"
            "//           res = C.contains(p, method, tol);\n//\n// Inputs:\n"
            "//           p - points (..., N, n)\n//           method - how containment is decided (optional):\n"
            '//             "exact" (default)   decided exactly\n'
            '//             "approx"            the same as "exact"\n'
            "//           tol - how far a point may lie outside; optional\n//\n// Outputs:\n"
            "//           res - one flag per point (..., N)\n//\n// See also: is_intersecting\n"
            '\n#include "cora/sets/capsule/capsule.h"\n')

    PATH = "src/sets/capsule/contains.cpp"

    def found(self, text, path=None):
        return docstring_rules.file_issues(path or self.PATH, text.split("\n"))

    def fails(self, text, message, path=None):
        found = self.found(text, path)
        self.assertTrue(any(message in issue for issue in found), found)

    def test_a_docstring_in_the_form_passes(self):
        self.assertEqual(self.found(self.GOOD), [])

    # Syntax: one call per line, a long call breaks after a comma
    def test_one_call_per_line(self):
        self.fails(self.GOOD.replace("C.contains(p);\n//           res = C.contains(p, method);",
                                     "C.contains(p);   res = C.contains(p, method);"), "one call per line")

    def test_a_call_breaks_after_a_comma_only(self):
        broken = self.GOOD.replace("C.contains(p, method, tol);", "C.contains(p,\n//               method, tol);")
        self.assertEqual(self.found(broken), [])
        self.fails(self.GOOD.replace("C.contains(p, method, tol);", "C.contains(p\n//               , method);"),
                   "breaks after a comma")
        self.fails(self.GOOD.replace("res = C.contains(p);", "res =\n//           C.contains(p);"),
                   "never before or after an operator")

    # Inputs and Outputs: one entry per line, the first included
    def test_an_entry_is_one_name_and_its_text(self):
        self.fails(self.GOOD.replace("p - points (..., N, n)", "p, q - points (..., N, n)"), "one `name - text` entry")
        self.fails(self.GOOD.replace("p - points (..., N, n)", "p (..., N, n), tol"), "one `name - text` entry")
        self.fails(self.GOOD.replace("tol - how far a point may lie outside",
                                     "tol - how far a point may lie outside; q - another"), "two entries on one line")

    def test_an_entry_is_not_only_a_type(self):
        self.fails(self.GOOD.replace("tol - how far a point may lie outside", "tol - a double"), "only a type")

    # a tensor states its shape
    def test_a_tensor_input_and_output_state_their_shape(self):
        self.fails(self.GOOD.replace("p - points (..., N, n)", "p - points"), "the tensor 'p' states its shape")
        self.fails(self.GOOD.replace("res - one flag per point (..., N)", "res - one flag per point"),
                   "output that is a tensor states its shape")

    # a string lists its values
    def test_a_string_lists_its_values(self):
        self.fails(self.GOOD.replace('//             "exact" (default)   decided exactly\n'
                                     '//             "approx"            the same as "exact"\n', ""),
                   "lists its admissible values")
        self.fails(self.GOOD.replace('"exact" (default)  ', '"exact"            '), "marked `(default)`")
        self.fails(self.GOOD.replace('//             "approx"', '//               "approx"'), "two spaces deeper")
        self.fails(self.GOOD.replace('"approx"            the', '"approx"   the'), "one column")

    # the header and the constructor file say the same
    def test_a_class_header_and_its_constructor_file_agree(self):
        text = self.GOOD.replace("contains - whether a capsule contains points",
                                 "capsule - the constructors\n//\n//           C = {x | |x - c|_2 <= r}")
        found = self.found(text, "src/sets/capsule/capsule.cpp")
        header = "differs from the one of include/cora/sets/capsule/capsule.h"
        self.assertTrue(any(header in i for i in found), found)

    def test_an_equation_stands_on_a_line_of_its_own(self):
        found = self.found(self.GOOD.replace("contains - whether", "capsule - whether"),
                           "src/sets/capsule/capsule.cpp")
        self.assertTrue(any("defining equation" in i for i in found), found)

    # no Operations section, no CORA in the description, no placeholder
    def test_no_operations_section(self):
        self.fails(self.GOOD.replace("// See also", "// Operations:\n//           contains\n//\n// See also"),
                   "no 'Operations:' section")

    def test_no_comparison_with_cora(self):
        self.fails(self.GOOD.replace("whether a capsule", "whether, as CORA's contains, a capsule"), "in terms of CORA")
        self.fails(self.GOOD.replace("whether a capsule", "whether (CORALean's x) a capsule"), "in terms of CORA")
        pointer = self.GOOD.replace("whether a capsule", "whether, see docs/cora-differences.md, a capsule")
        self.assertEqual(self.found(pointer), [])
        # the oracle is about CORALean
        self.assertEqual(self.found("// x - CORALean's x\n", "src/global/oracle/x.cpp"), [])

    def test_a_doc_comment_does_not_compare_with_cora(self):
        found = self.found(self.GOOD + "\n/// The radius (CORA's radius).\n", "include/cora/sets/capsule/x.h")
        self.assertTrue(any("doc comment" in i for i in found), found)

    def test_an_optional_argument_says_so(self):
        self.fails(self.GOOD.replace("how far a point may lie outside; optional", "how far a point may lie outside"),
                   "'tol' has a default")

    def test_an_entry_does_not_only_repeat_the_type(self):
        self.fails(self.GOOD.replace("p - points (..., N, n)", "p - a Tensor"), "only repeats the type")

    def test_no_cora_in_the_description(self):
        described = self.GOOD.replace("capsule contains points\n//\n",
                                      "capsule contains points\n//\n// The test of CORA's contains_.\n//\n")
        self.fails(described, "in terms of CORA")
        pointer = described.replace("contains_.", "contains_ differs (docs/cora-differences.md).")
        self.assertEqual(self.found(pointer), [])

    def test_no_placeholder(self):
        text = self.GOOD.replace("contains - whether a capsule contains points", "contains - the contains of Capsule")
        self.fails(text, "placeholder")
        self.fails(self.GOOD.replace("res - one flag per point (..., N)", "res - a std::pair<Tensor, Tensor>"),
                   "only a type")

    # the values of a string are the values of the code (the capsule's methods are those of check_predicate_method)
    def test_the_documented_values_are_the_values_of_the_code(self):
        self.assertEqual(docstring_rules.value_mismatches(self.PATH, self.GOOD.split("\n")), [])
        typo = docstring_rules.value_mismatches(self.PATH, self.GOOD.replace('"approx" ', '"aprox"  ').split("\n"))
        self.assertTrue(any("aprox" in issue for issue in typo), typo)
        text = self.GOOD.replace('//             "approx"', "//   x")
        gone = docstring_rules.value_mismatches(self.PATH, text.split("\n"))
        self.assertTrue(any("lists ['exact']" in issue for issue in gone), gone)

    # the list of the files that are not converted yet only holds files that exist and still break a rule
    def test_the_list_holds_existing_files(self):
        listed = sorted(docstring_rules.unconverted())
        self.assertEqual(listed, sorted(set(listed)))
        for path in listed:
            self.assertTrue((ROOT / path).is_file(), f"{path} is listed but does not exist")


def steps(k):
    """A body of k steps, each with its numbered comment."""
    return "".join(f"    // {i}. step {i}\n    a();\n" for i in range(1, k + 1))


# the comment above a step of a main function
STEP = "    // 1. the steps\n"


# the statement limit and the numbered steps of a main function
class MainSteps(unittest.TestCase):
    # a main function of a fake file under src/
    PATH = "src/sets/zonotope/plus.cpp"

    @staticmethod
    def file(body, head="Zonotope Zonotope::plus(const Zonotope &Z) const {"):
        return (f"// plus - the sum\n\n{BEGIN}\n\nnamespace cora {{\n\n{AUX}\n\n{MAIN}\n\n{head}\n{body}}}\n\n"
                f"}} // namespace cora::sets\n\n{END}\n")

    def issues(self, body, head="Zonotope Zonotope::plus(const Zonotope &Z) const {"):
        # the issues of the function with the given body
        issues = []
        layout.check_main_steps(self.PATH, self.file(body, head).split("\n"), issues)
        return issues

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
        self.assertEqual(self.issues(body, head), [])

    # the files outside the rule
    def test_basic_and_test_files_are_out_of_scope(self):
        for path in ("src/sets/zonotope/basic.cpp", "src/global/python/bindings.cpp", "tests/x.cpp"):
            issues = []
            layout.check_main_steps(path, self.file("    a();\n" * 30).split("\n"), issues)
            self.assertEqual(issues, [])

    # a private file has the step rules, unless it is on the list of the files not converted yet
    def test_a_private_file_has_the_step_rules(self):
        path = "src/sets/zonotope/private/priv_x.cpp"
        self.assertTrue(layout.is_steps_file(path))
        # thirty statements are over the limit of ten
        issues = []
        layout.check_main_steps(path, self.file("    a();\n" * 30).split("\n"), issues)
        self.assertTrue(any("at most 10" in i for i in issues), issues)

    def test_a_listed_file_is_exempt_until_it_follows_the_rules(self):
        path = "src/sets/zonotope/private/priv_x.cpp"
        listed = layout.steps_unconverted
        try:
            # a listed file with thirty statements is exempt
            layout.steps_unconverted = lambda: {path}
            issues = []
            layout.check_main_steps(path, self.file("    a();\n" * 30).split("\n"), issues)
            self.assertEqual(issues, [])
            # a listed file that follows the rules is asked to leave the list
            layout.check_main_steps(path, self.file(steps(3)).split("\n"), issues)
            self.assertTrue(any("remove it from" in i for i in issues), issues)
        finally:
            layout.steps_unconverted = listed

    def test_the_list_of_unconverted_files_holds_existing_files(self):
        listed = sorted(layout.steps_unconverted())
        self.assertEqual(listed, sorted(set(listed)))
        for path in listed:
            self.assertTrue((ROOT / path).is_file(), f"{path} is listed but does not exist")

    def test_a_one_line_body_ends_on_its_line(self):
        # the function after a `{ ... }` body is found, and the one-liner has no steps of its own
        text = self.file("    // 1. a\n    a();\n").replace(
            "}\n\n} // namespace", "}\n\nint Zonotope::dim() const { return n_; }\n\n} // namespace")
        found = layout.main_functions(text.split("\n"))
        self.assertEqual([(name, body == []) for name, _, _, body in found],
                         [("Zonotope::plus", False), ("Zonotope::dim", True)])

    def test_oracle_and_backend_files_have_no_step_rules(self):
        for path in ("src/global/oracle/linear_sys.cpp", "src/global/backend/x.cpp"):
            self.assertFalse(layout.is_steps_file(path))
        # a late input check in the oracle's translation is no issue
        late = "    // check inputs\n    InputChecks checks;\n    if (checks.on()) aux_check_late(x);\n"
        found = layout.check_file("src/global/oracle/x.cpp", self.file(late).split("\n"))
        self.assertFalse([i for i in found if "late input" in i])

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
        # a statement without a comment, a one-statement body, an unnumbered comment, four statements in one step
        for body in (good + "\n    c();\n", "    return a();\n", "    // the sum\n    return a();\n",
                     "    // 1. a and b\n    a();\n    b();\n    c();\n    d();\n"):
            self.assertTrue(any("numbered comment" in i for i in self.issues(body)), body)
        # the input checks are not steps
        guard = "    // check inputs\n    InputChecks checks;\n    if (checks.on()) aux_check_inputs(x);\n\n"
        self.assertEqual(self.issues(guard + "    // 1. a\n    return a();\n"), [])

    # a numbered comment covers up to MAX_GROUP statements below it (#445)
    def test_one_step_groups_a_few_trivial_statements(self):
        self.assertEqual(self.issues("    // 1. a\n    a();\n    b();\n    c();\n"), [])
        self.assertEqual(self.issues("    // 1. a\n    a();\n    b();\n\n    // 2. c\n    c();\n"), [])
        # a fourth statement, an empty line, a loop or a branch ends the group
        loop = "    for (int i = 0; i < n; ++i) {\n        a();\n    }\n"
        for body in ("    // 1. a\n    a();\n    b();\n    c();\n    d();\n",
                     "    // 1. a\n    a();\n\n    b();\n",
                     "    // 1. a\n    a();\n" + loop,
                     "    // 1. a\n" + loop + "    a();\n"):
            self.assertTrue(any("numbered comment" in i for i in self.issues(body)), body)
        # every statement still counts toward the limit of 10
        self.assertTrue(any("at most 10" in i for i in self.issues(steps(9) + "    // 10. a\n    a();\n    b();\n")))

    def test_fix_drops_the_comments_that_repeat(self):
        body = ("    // 1. the entries\n    a();\n    // 2. room for them\n    b();\n"
                "    // 3. room for them\n    c();\n    // 4. room for them\n    d();\n    // 5. e\n    e();\n")
        fixed = main_steps.renumber(self.file(body).split("\n"))
        self.assertEqual([x.strip() for x in fixed if x.startswith("    ")],
                         ["// 1. the entries", "a();", "// 2. room for them", "b();", "c();", "d();",
                          "// 3. e", "e();"])
        # a repeat above a loop stays, and so does one past the group
        loop = "    for (int i = 0; i < n; ++i) {\n        a();\n    }\n"
        kept = "    // 1. a\n    a();\n    // 2. a\n" + loop
        self.assertEqual(main_steps.renumber(self.file(kept).split("\n")), self.file(kept).split("\n"))

    # the steps in a loop or branch body (#444)
    LOOP = "    // 3. per member\n    for (const Capsule &C : Cs) {\n%s    }\n"

    def nested(self, inner):
        return self.issues(steps(2) + self.LOOP % inner)

    def test_the_steps_of_a_body_carry_the_number_of_their_step(self):
        self.assertEqual(self.nested("        // 3.a x\n        a();\n        // 3.b y\n        b();\n"), [])
        # a body with one idea takes none; one letter alone, the wrong number or letter fail
        self.assertEqual(self.nested("        a();\n        b();\n"), [])
        for inner in ("        // 3.a x\n        a();\n",
                      "        // 2.a x\n        a();\n        // 2.b y\n        b();\n",
                      "        // 3.a x\n        a();\n        // 3.c y\n        b();\n",
                      "        // 3. x\n        a();\n        // 3. y\n        b();\n"):
            self.assertTrue(any("loop or branch body" in i for i in self.nested(inner)), inner)

    def test_every_branch_body_restarts_at_a(self):
        branch = ("    // 3. either\n    if (a) {\n        // 3.a x\n        a();\n        // 3.b y\n        b();\n"
                  "    } else {\n        // 3.a z\n        c();\n        // 3.b w\n        d();\n    }\n")
        self.assertEqual(self.issues(steps(2) + branch), [])

    def test_fix_numbers_the_steps_of_a_body(self):
        body = steps(2) + self.LOOP % "        // 7. x\n        a();\n        // 7. y\n        b();\n"
        fixed = main_steps.renumber(self.file(body).split("\n"))
        self.assertEqual([x.strip() for x in fixed if x.startswith("        //")], ["// 3.a x", "// 3.b y"])
        # one comment alone loses its number
        body = steps(2) + self.LOOP % "        // 3.a x\n        a();\n"
        fixed = main_steps.renumber(self.file(body).split("\n"))
        self.assertEqual([x.strip() for x in fixed if x.startswith("        //")], ["// x"])


# the comment rules
class Comments(unittest.TestCase):
    def fails(self, text, message, name="test_plus.cpp"):
        found = check(text, name)
        self.assertTrue(any(message in issue for issue in found), found)

    def test_a_run_of_code_needs_a_comment(self):
        def with_statements(count):
            return CPP_TEST.replace("    helper();\n", "".join(f"    x{k} = {k};\n" for k in range(count)))

        self.fails(with_statements(19), "without a comment")
        self.assertEqual(check(with_statements(18)), [])

    def test_a_block_comment_is_one_line(self):
        self.fails(CPP_TEST.replace("    helper();", "    // first\n    // second\n    helper();"), "block comment")

    def test_a_doc_comment_has_three_lines(self):
        self.fails(CPP_TEST.replace("void helper", "/// a\n/// b\n/// c\n/// d\nvoid helper"), "doc comment of 4")

    def test_python_docstrings_have_three_lines(self):
        docstring = '    """a\n    b\n    c\n    d"""\n'
        self.fails(PY_MODULE.replace("    # the sum\n", docstring), "docstring of 4", "plus.py")


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import docstring_rules  # noqa: E402
import generate_syntax_forms  # noqa: E402
import layout  # noqa: E402
import main_steps  # noqa: E402
import syntax_forms  # noqa: E402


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
                self.fails(CPP_TEST, "CORA file cites papers", "src/sets/zonotope/test_plus.cpp")
                self.assertEqual(check(self.WITH, "src/sets/zonotope/test_plus.cpp"), [])
                self.assertEqual(check(CPP_TEST, "tests/sets/zonotope/test_plus.cpp"), [])
            finally:
                layout.CORA_REFERENCES = saved


class CoraReferencesList(unittest.TestCase):
    def test_the_list_lists_the_files_with_entries_and_check_compares_it(self):
        # a fake CORA with one file with an entry, one with only '-' and one unit test
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "cora_references", Path(layout.__file__).with_name("cora_references.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "a.m").write_text("% References:\n%    [1] A. B. \"T\", V 2000\n%\n")
            (folder / "b.m").write_text("% References:\n%    -\n%\n")
            (folder / "unitTests").mkdir()
            (folder / "unitTests" / "c.m").write_text("% References:\n%    [1] X\n%\n")
            self.assertEqual(module.references_of(str(folder / "a.m")), ['[1] A. B. "T", V 2000'])
            self.assertEqual(module.references_of(str(folder / "b.m")), [])
            # the stored list is not this fake's list
            self.assertEqual(module.main(str(folder), check=True), 1)


class PythonLoadTimeHelpers(unittest.TestCase):
    def test_a_helper_the_operation_needs_at_load_time_stands_above_it(self):
        helper = "def helper(a):\n    # the helper\n    return a\n\n"
        text = PY_MODULE.replace("import os\n\n\ndef plus", f"import os\n\n\n{helper}\ndef plus")
        text = text.replace(f"{PY_AUX}\n\n{helper}", "")
        self.assertEqual(check(text, "plus.py"), [])


class SyntaxForms(unittest.TestCase):
    """The Syntax block lists every overload, and the optional arguments dropped in turn once."""

    def check(self, syntax, header=None, path="src/sets/zonotope/plus.cpp"):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "src/sets/zonotope")
            folder.mkdir(parents=True)
            (folder / "zonotope.h").write_text(header or SYNTAX_HEADER)
            lines = SYNTAX_CPP.replace("SYNTAX", syntax).split("\n")
            return syntax_forms.check_file(path, lines, root)

    def test_the_declared_forms_are_counted(self):
        # plus(Z2) is one form, plus(I, tol = 0) two, the static plus(p, Z) one
        rows = ["Zres = Z.plus(Z2);", "Zres = Z.plus(I);", "Zres = Z.plus(I, tol);", "Zres = Zonotope::plus(p, Z);"]
        self.assertEqual(self.check("\n//           ".join(rows)), [])

    def test_a_missing_form_is_reported(self):
        # two of the four forms
        found = self.check("Zres = Z.plus(Z2);\n//           Zres = Z.plus(I, tol);")
        self.assertTrue(any("lists 2 call forms" in m and "have 4" in m for m in found), found)

    def test_forms_on_one_line_are_reported(self):
        # all four forms, two of them on one line
        found = self.check("Zres = Z.plus(Z2);   Zres = Z.plus(I);\n//           Zres = Z.plus(I, tol);\n"
                           "//           Zres = Zonotope::plus(p, Z);")
        self.assertTrue(any("several call forms on one line" in m for m in found), found)

    def test_a_form_can_continue_on_a_deeper_line(self):
        block = ["Zres = Z.plus(I,", "           tol);", "Zres = Z.plus(Z2);"]
        self.assertEqual(syntax_forms.listed_forms(block), ["Zres = Z.plus(I, tol)", "Zres = Z.plus(Z2)"])

    def test_the_optional_arguments_are_dropped_once(self):
        calls = [("Z.unite", ["A"]), ("Z.unite", ["A", "method"]), ("Z.unite", ["I"]), ("Z.unite", ["I", "method"])]
        self.assertEqual(syntax_forms.repeated(calls), {2: ("method",)})
        # the same arguments of another function are shown there too
        self.assertEqual(syntax_forms.repeated(calls[:2] + [("Z.join", c[1]) for c in calls[2:]]), {})
        # the short form is refused, and Inputs must say that the argument is optional
        inputs = ["// Inputs:", "//           method - how it is enclosed", "//"]
        listed = ["Zu = Z.unite(A)", "Zu = Z.unite(A, method)", "Zu = Z.unite(I)", "Zu = Z.unite(I, method)"]
        self.assertIn("repeats", syntax_forms.repeated_issues(inputs, listed)[0])
        full = [listed[k] for k in (0, 1, 3)]
        self.assertIn("optional", syntax_forms.repeated_issues(inputs, full)[0])
        inputs[1] += " (optional)"
        self.assertEqual(syntax_forms.repeated_issues(inputs, full), [])

    def test_what_cannot_be_counted_is_skipped(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "src/sets/zonotope").mkdir(parents=True)
            header = SYNTAX_HEADER + "template <class T> void tmpl(T x);\n"
            Path(root, "src/sets/zonotope/zonotope.h").write_text(header)
            # a file name and why it is not counted
            for path, reason in (("src/sets/zonotope/basic.cpp", "several operations"),
                                 ("src/sets/zonotope/zonotope.cpp", "constructors"),
                                 ("src/sets/zonotope/tmpl.cpp", "template"),
                                 ("src/sets/zonotope/nothing.cpp", "no declaration"),
                                 ("tests/sets/zonotope/plus.cpp", "not a library")):
                found, why = syntax_forms.declared(path, SYNTAX_CPP.split("\n"), root)
                self.assertEqual(found, [], path)
                self.assertIn(reason, why)

    def test_the_header_is_read_past_comments_bodies_and_defaults(self):
        # a comment, an inline body and a default argument `= {}` do not disturb the reading
        decls = syntax_forms.parse_header(SYNTAX_HEADER)
        forms = {(d.name, len(d.forms)) for d in decls}
        self.assertEqual({d.name for d in decls}, {"plus", "other"})
        self.assertEqual(sum(len(d.forms) for d in decls if d.name == "plus"), 4)
        self.assertIn(("other", 3), forms)

    def test_the_generator_adds_the_missing_forms_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "src/sets/zonotope")
            folder.mkdir(parents=True)
            (folder / "zonotope.h").write_text(SYNTAX_HEADER)
            # a block with two of the four forms, on one line
            lines = SYNTAX_CPP.replace("SYNTAX", "Zres = Z.plus(Z2);   Zres = Z.plus(I, tol);").split("\n")
            path = "src/sets/zonotope/plus.cpp"
            new, added, _ = generate_syntax_forms.rewrite(path, lines, root)
            self.assertEqual(added, 2)
            self.assertEqual(syntax_forms.check_file(path, new, root), [])
            self.assertIn("//           Zres = Z.plus(I);", new)
            self.assertIn("//           Zres = Zonotope::plus(p, Z);", new)
            again, _, _ = generate_syntax_forms.rewrite(path, new, root)
            self.assertEqual(again, new)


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


class Sections(unittest.TestCase):
    def fails(self, text, message, name="test_plus.cpp"):
        found = check(text, name)
        self.assertTrue(any(message in issue for issue in found), found)

    def test_two_empty_lines_above_and_one_below(self):
        with_section = CPP_TEST.replace("    helper();\n", f"    helper();\n\n\n{SECTION_LINE}\n\n    return 1;\n")
        self.assertEqual(check(with_section), [])
        # one empty line above, three above, none below, two below
        self.fails(with_section.replace(f"\n\n\n{SECTION_LINE}", f"\n\n{SECTION_LINE}"), "two empty lines above")
        self.fails(with_section.replace(f"\n\n\n{SECTION_LINE}", f"\n\n\n\n{SECTION_LINE}"), "two empty lines above")
        self.fails(with_section.replace(f"{SECTION_LINE}\n\n", f"{SECTION_LINE}\n"), "one empty line below")
        self.fails(with_section.replace(f"{SECTION_LINE}\n\n", f"{SECTION_LINE}\n\n\n"), "one empty line below")

    def test_the_start_of_a_block_has_none_above(self):
        opening = CPP_TEST.replace("int main() {\n", f"int main() {{\n{SECTION_LINE}\n\n")
        self.assertEqual(check(opening), [])
        self.fails(opening.replace("{\n" + SECTION_LINE, "{\n\n" + SECTION_LINE), "no empty line above")
        # a Python block: after the colon of its first line
        module = PY_MODULE.replace("    # the sum\n", f"    {PY_SECTION}\n\n    # the sum\n")
        self.assertEqual(check(module, "plus.py"), [])
        self.fails(module.replace(f"\n    {PY_SECTION}", f"\n\n    {PY_SECTION}"), "no empty line above", "plus.py")

    def test_after_a_marker_the_marker_rule_decides(self):
        # the section line right under MAIN, one empty line between
        after = CPP_TEST.replace(f"{MAIN}\n\n", f"{MAIN}\n\n{SECTION_LINE}\n\n")
        self.assertEqual(check(after), [])
        self.fails(after.replace(f"{SECTION_LINE}\n\n", f"{SECTION_LINE}\n"), "one empty line below")

    def test_a_section_right_below_another_has_one_empty_line(self):
        two = CPP_TEST.replace("    helper();\n", f"    helper();\n\n\n{SECTION_LINE}\n\n{SECTION_LINE}\n\n")
        self.assertEqual(check(two), [])

    def test_python_sections_follow_the_same_rule(self):
        body = f"    x = 1\n\n\n    {PY_SECTION}\n\n    return helper(a) + b\n"
        module = PY_MODULE.replace("    return helper(a) + b\n", body)
        self.assertEqual(check(module, "plus.py"), [])
        short = module.replace(f"\n\n\n    {PY_SECTION}", f"\n\n    {PY_SECTION}")
        self.fails(short, "two empty lines above", "plus.py")

    def test_a_shell_file_follows_the_rule(self):
        # a section in a shell file, then without one of the empty lines above
        text = SH.replace("echo hi\n", "echo hi\n\n\n# Steps " + "-" * 20 + "\n\necho ho\n")
        self.assertEqual(layout.check_other_file("scripts/run.sh", text.split("\n")), [])
        found = layout.check_other_file("scripts/run.sh", text.replace("\n\n\n# Steps", "\n\n# Steps").split("\n"))
        self.assertTrue(any("two empty lines above" in issue for issue in found), found)


class HeaderSections(unittest.TestCase):
    """The sections of the header of a set or dynamics class (#400): data first, the fixed order, the file of
    each declaration, the sorted sections, the empty line below a doc comment."""

    def problems(self, text):
        return layout.check_header_sections(HEADER_PATH, text.split("\n"), HEADER_DEFS)

    def fails(self, text, message):
        found = self.problems(text)
        self.assertTrue(any(message in issue for issue in found), found)

    def test_a_header_in_order_passes(self):
        self.assertEqual(self.problems(HEADER), [])

    def test_other_headers_are_not_covered(self):
        self.assertEqual(layout.check_header_sections("include/cora/global/rng.h", HEADER.split("\n"), {}), [])

    # the data members
    def test_the_data_members_come_first(self):
        member, ctor = "    Tensor c_; ///< the center\n", "    explicit Box(Tensor c, Tensor r);\n"
        moved = HEADER.replace(member, "").replace(ctor, ctor + member)
        self.fails(moved, "a data member after a function")

    def test_a_data_member_needs_its_comment_and_its_line(self):
        self.fails(HEADER.replace(" ///< the center", ""), "without a comment")
        self.fails(HEADER.replace("    Tensor c_; ///< the center\n    Tensor r_;", "    Tensor c_, r_;"),
                   "one data member per line")

    # the sections and their files
    def test_the_sections_are_in_order(self):
        swapped = HEADER.replace("// Basic", "// Tmp").replace("// Operators", "// Basic")
        swapped = swapped.replace("// Tmp", "// Operators")
        self.fails(swapped, "stands after")

    def test_a_declaration_stands_under_the_section_of_its_file(self):
        self.fails(HEADER.replace("// Operators", "// Basic"), "belongs to the section 'Operators'")
        self.fails(HEADER.replace("    Box abs() const;\n", "").replace(
            "    explicit Box(Tensor c, Tensor r);\n", "    explicit Box(Tensor c, Tensor r);\n    Box abs() const;\n"),
            "belongs to the section 'Operations'")

    def test_the_operations_are_sorted_by_the_name_of_their_file(self):
        absolute, plus = "    Box abs() const;\n", "    Box plus(const Box &B) const;\n"
        flipped = HEADER.replace(absolute, "@A").replace(plus, absolute).replace("@A", plus)
        self.fails(flipped, "sort 'Operations' by the file name")

    def test_an_unknown_section_is_refused(self):
        self.fails(HEADER.replace("// Operations", "// Arithmetic"), "is none of")

    # the private members and the free operators have a section line of their own
    def test_the_private_members_have_their_section(self):
        self.fails(HEADER.replace(marker("Private") + "\n\n", ""), "'// Private ---'")

    def test_free_operators_stand_under_their_divider(self):
        text = HEADER.replace("};\n", "};\n\nBox operator-(const Box &B);\n")
        self.fails(text, "stand under a divider at the margin")
        divider = "// Operators " + "-" * 87
        self.assertEqual(self.problems(text.replace("\nBox operator-", f"\n{divider}\n\nBox operator-")), [])

    # the overrides, the sort and the doc comments
    def test_the_overrides_have_their_section(self):
        self.fails(HEADER.replace(marker("Implementation of ContSet") + "\n", ""), "'Implementation of <base>'")

    def test_the_sort_puts_a_header_in_order_and_is_idempotent(self):
        import header_sections
        shuffled = HEADER.replace("    Box abs() const;\n", "").replace(
            "    explicit Box(Tensor c, Tensor r);\n", "    explicit Box(Tensor c, Tensor r);\n    Box abs() const;\n")
        once, notes = header_sections.sort_header(HEADER_PATH, shuffled, HEADER_DEFS)
        self.assertEqual(self.problems(once), [])
        self.assertEqual(notes, [])
        self.assertEqual(header_sections.sort_header(HEADER_PATH, once, HEADER_DEFS)[0], once)
        self.assertEqual(once.count("/// The sum of the boxes."), 1)

    # the empty line below a doc comment
    def test_a_doc_comment_stays_on_its_declaration(self):
        found = []
        layout.check_function_docs(["/// the sum", "", "Box plus();"], "cpp", found)
        self.assertTrue(any("empty line between a doc comment" in x for x in found), found)
        found = []
        fine = ["/// the sum", "Box plus();", "", "// a comment", "int a_; ///< x", "", "/// end", "};"]
        layout.check_function_docs(fine, "cpp", found)
        self.assertEqual(found, [])


class BindingSections(unittest.TestCase):
    """The binders of the binding files (scripts/ci/header_sections.py, #453)."""

    def problems(self, text, path=None):
        return layout.check_binding_sections(path or BINDING_PATH, text.split("\n"), BINDING_DECLARED)

    def fails(self, text, message):
        found = self.problems(text)
        self.assertTrue(any(message in issue for issue in found), found)

    # a binder in order, and the files that the rule leaves alone
    def test_a_binder_in_order_passes(self):
        self.assertEqual(self.problems(BINDING), [])

    def test_the_binding_of_a_module_has_topic_sections(self):
        text = BINDING.replace(marker("Basic"), "    // Anything " + "-" * 60)
        path = "src/global/python/bindings/bind_help.cpp"
        self.assertEqual(layout.check_binding_sections(path, text.split("\n")), [])

    def test_the_nn_bindings_are_not_covered_yet(self):
        text = BINDING.replace("    py::class_", "    // a comment\n    py::class_")
        self.assertEqual(self.problems(text, "src/global/python/bindings/bind_train.cpp"), [])
        self.assertNotEqual(self.problems(text), [])

    # the comments, the sections and the statements of a class binder
    def test_a_comment_is_refused(self):
        above = BINDING.replace("    cls.def(\"center\"", "    // the center\n    cls.def(\"center\"")
        self.fails(above, "a comment in a binder")
        self.fails(BINDING.replace("docs::Box_plus)", "docs::Box_plus) // the sum"), "a comment in a binder")

    def test_the_sections_are_those_of_the_header_in_its_order(self):
        self.fails(BINDING.replace("// Basic", "// Arithmetic"), "is none of")
        swapped = BINDING.replace("// Basic", "// Tmp").replace("// Operations", "// Basic")
        swapped = swapped.replace("// Tmp", "// Operations")
        self.fails(swapped, "stands after")

    def test_one_statement_stands_under_a_section(self):
        two = BINDING.replace("docs::Box_center)\n        .def(", "docs::Box_center);\n    cls.def(")
        self.fails(two, "holds 2 statements")

    # the names of the helpers
    def test_a_helper_is_not_named_new_or_numbered(self):
        for name in ("aux_new", "aux_new_2", "aux_box_new", "aux_plus_3"):
            self.fails(BINDING + f"auto {name}(const Box &B) {{ return B; }}\n", "is named by its input")
        self.assertEqual(self.problems(BINDING + "auto aux_from_arrays(const Box &B) { return B; }\n"), [])

    # the names under their sections, and the lambdas
    def test_a_name_stands_under_the_section_of_its_declaration(self):
        moved = BINDING.replace("    cls.def(\"abs\"", "    cls.def(\"center\", &aux_center)\n        .def(\"abs\"")
        self.fails(moved, "center is declared under Basic")

    def test_a_lambda_of_several_lines_is_refused(self):
        long = BINDING.replace("&aux_abs", "[](const Box &B) {\n        return B.abs();\n    }")
        self.fails(long, "a lambda of several lines")
        short = BINDING.replace("&aux_abs", "[](const Box &B) { return B.abs(); }")
        self.assertEqual(self.problems(short), [])


# the comment that an editor shows: the rules of #384, one fake header at a time
@unittest.skipUnless(importlib.util.find_spec("clang"), "libclang is not installed")
class Hover(unittest.TestCase):
    """The comment an editor shows for a declaration (scripts/ci/hover_comments.py, #384), on fake headers.
    libclang is a quality tool: the checks job has it and runs these, the build jobs do not."""

    def problems(self, text):
        import hover_comments
        flags = hover_comments.include_flags()
        decls = hover_comments.read_declarations(hover_comments.make_index(), PROBE, flags, text)
        return hover_comments.check_declarations(PROBE, decls) + hover_comments.check_dividers(PROBE, text.split("\n"))

    def fails(self, text, message):
        found = self.problems(text)
        self.assertTrue(any(message in issue for issue in found), found)

    # a header whose class and public declarations have a comment passes
    def test_a_header_with_a_comment_per_declaration_passes(self):
        self.assertEqual(self.problems(PROBE_OK), [])

    # a class and a public declaration need a comment of their own
    def test_a_class_without_a_comment_fails(self):
        self.fails(PROBE_OK.replace("/// A box.\n", ""), "class Box: no comment")

    def test_a_public_declaration_without_a_comment_fails(self):
        self.fails(PROBE_OK.replace("    /// The sum.\n", ""), "plus: no comment")

    # a private declaration needs none, and an author block is no comment
    def test_a_private_declaration_needs_no_comment(self):
        self.assertEqual(self.problems(PROBE_OK.replace("    int hidden_;", "    int hidden_;\n    int other_;")), [])

    def test_an_author_block_as_the_comment_fails(self):
        block = "// Authors:       Claude Opus 5.5\n// Written:       01-December-2026\n"
        self.fails(PROBE_OK.replace("/// A box.\n", block), "author block")

    def test_an_empty_line_between_comment_and_declaration_fails(self):
        self.fails(PROBE_OK.replace("// A box.\nclass", "// A box.\n\nclass").replace("/// A box.", "// A box."),
                   "empty line stands between")

    # dividers: attached, without an empty line below, and as they are meant
    def test_a_divider_attached_to_a_declaration_fails(self):
        divider = "    // Arithmetic " + "-" * 20
        self.fails(PROBE_OK.replace("    /// The sum.", divider + "\n    /// The sum."), "holds a divider")

    def test_a_divider_without_an_empty_line_below_fails(self):
        divider = "    // Arithmetic " + "-" * 80
        self.fails(PROBE_OK.replace("    /// The sum.", divider + "\n    /// The sum."), "no empty line below")

    def test_a_divider_with_an_empty_line_and_an_own_comment_passes(self):
        divider = "    // Arithmetic " + "-" * 80
        self.assertEqual(self.problems(PROBE_OK.replace("    /// The sum.", divider + "\n\n    /// The sum.")), [])

    # basic.cpp and operators.cpp: the comment of the function, and a module docstring without an author block
    def test_a_function_of_basic_needs_its_own_comment(self):
        found = check(BASIC.replace("// the element dims\n", ""), "src/sets/zonotope/basic.cpp")
        self.assertTrue(any("no comment of its own" in x for x in found), found)
        self.assertFalse(any("no comment of its own" in x for x in check(BASIC, "src/sets/zonotope/basic.cpp")))

    def test_a_module_docstring_with_an_author_block_fails(self):
        text = PY_MODULE.replace('"""plus - the sum\n"""', '"""plus - the sum\n\nAuthors:       Claude Sonnet 5.5\n"""')
        self.assertTrue(any("belongs below the docstring" in x for x in check(text, "plus.py")))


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

PROBE = "include/cora/probe_hover.h"

# a header whose class and public declarations have a comment each; the private ones need none
PROBE_OK = ("namespace cora {\n\n/// A box.\nclass Box {\n  public:\n    /// The sum.\n"
            "    Box plus(const Box &B) const;\n\n  private:\n    int hidden_;\n};\n\n} // namespace cora\n")

HEADER_PATH = "include/cora/sets/box/box.h"
HEADER_DEFS = {"Box": [("box", ("Tensor", "Tensor")), ("box", ("Tensor", "Tensor", "int"))],
               "center": [("basic", ())], "operator+": [("operators", ("Box",))], "abs": [("abs", ())],
               "plus": [("plus", ("Box",))], "dim_impl": [("basic", ())]}


def marker(name):
    import header_sections
    return header_sections.marker_line(name)


# a header in order: data first, the sections in their order, the overrides, the private members
HEADER = "\n".join([
    "class Box : public ContSet {", "  private:", marker("Data"), "    Tensor c_; ///< the center",
    "    Tensor r_; ///< the radius", "", "  public:", "    static constexpr ClassId kClassId = ClassId::box;", "",
    marker("Construction"), "", "    explicit Box(Tensor c, Tensor r);", "", marker("Basic"), "",
    "    const Tensor &center() const { return c_; }", "", marker("Operators"), "",
    "    Box operator+(const Box &B) const;", "", marker("Operations"), "", "    /// The absolute value.",
    "    Box abs() const;", "", "    /// The sum of the boxes.", "    Box plus(const Box &B) const;", "",
    "  protected:", marker("Implementation of ContSet"), "", "    int64_t dim_impl() const override;", "",
    "  private:", marker("Private"), "", "    Box(Tensor c, Tensor r, int k);", "};", ""])


# the binding of a class (#453): the sections of its header, one statement under each, no comments, no long lambdas
BINDING_PATH = "src/global/python/bindings/bind_box.cpp"
BINDING_DECLARED = ({"Box": {"Construction"}, "center": {"Basic"}, "plus": {"Operations"}, "abs": {"Operations"}},
                    ("Construction", "Basic", "Conversions", "Operators", "Operations"), "Box")
BINDING = "\n".join([
    "void bind_box(py::module_ &m) {", "    py::class_<Box, ContSet> cls(m, \"Box\", docs::Box);", "", "",
    marker("Construction"), "", "    cls.def(py::init<const Tensor &>(), py::arg(\"c\"), docs::Box_Box);", "", "",
    marker("Basic"), "", "    cls.def(\"center\", &aux_center, docs::Box_center)",
    "        .def(\"to_array\", &aux_to_array, \"A name that the header lacks\");", "", "",
    marker("Operations"), "", "    cls.def(\"abs\", &aux_abs, docs::Box_abs)",
    "        .def(\"plus\", &aux_plus, docs::Box_plus);", "}", ""])


# a header with a documented overload, an inline definition, a static overload and defaults
SYNTAX_HEADER = ("#pragma once\nclass Zonotope {\npublic:\n"
          "    /// plus a zonotope (a comment with plus(Z, W) in it)\n"
          "    Zonotope plus(const Zonotope &Z2) const;\n"
          # an inline body and a default, a static overload, and a default `= {}` with braces
          "    Zonotope plus(const Interval &I, Tol tol = std::nullopt) const { return {}; }\n"
          "    static Zonotope plus(const Tensor &p, const Zonotope &Z);\n"
          "    std::vector<int> other(const std::vector<int> &v = {}, int k = 1) const;\n};\n")

SYNTAX_CPP = ("// plus - the sum\n//\n// Syntax:\n//           SYNTAX\n//\n// Inputs:\n"
              "//           Z2, I, p - sets\n//           tol - tolerance\n\n"
              '#include "cora/sets/zonotope/zonotope.h"\n')


# a section line of a C++ function and of a Python one
SECTION_LINE = "    // Parameters " + "-" * 40
PY_SECTION = "# Parameters " + "-" * 40

FIELDS = ("// Authors:       Claude Opus 5.5\n// Written:       02-November-2026\n// Last update:   ---\n"
          "// Reviewed:      ---\n")

BASIC = (f"// basic - the small functions of a zonotope\n\n// CORA authors: Matthias Althoff\n"
         f"// CORA: contSet/@zonotope/dim.m\n\n{BEGIN}\n\n#include \"x.h\"\n\nnamespace cora::sets {{\n\n\n{MAIN}\n\n"
         f"{layout.banner('elem_shape')}\n{FIELDS}\n// the element dims\nShape Zonotope::elem_shape() const {{\n"
         f"    return c_.shape();\n}}\n\n\n{layout.banner('batch_shape')}\n{FIELDS}\n// the batch dims\n"
         f"Shape Zonotope::batch_shape() const {{ return c_.shape(); }}\n\n}} // namespace cora::sets\n\n{END}\n")


def check(text, name="test_plus.cpp"):
    return layout.check_file(name, text.split("\n"))


class GuaranteeLine(unittest.TestCase):
    """The line 'Guarantee: exact | outer | inner' of a docstring (#543): the check of docstring_rules.py."""

    PATH = "src/sets/capsule/contains.cpp"

    def found(self, line, output="res - one flag per point (..., N)"):
        """The issues of the good docstring with an output and a line after Outputs."""
        # the output replaced, the line put after Outputs
        text = DocstringRules.GOOD.replace("res - one flag per point (..., N)", output)
        text = text.replace("//\n// See also:", "//\n" + line + "\n//\n// See also:") if line else text
        return docstring_rules.guarantee_issues(self.PATH, text.split("\n"))

    def test_the_three_values_pass(self):
        for value in ("exact", "outer", "inner"):
            self.assertEqual(self.found("// Guarantee: " + value), [], value)
        self.assertEqual(self.found(""), [])

    def test_another_value_fails(self):
        self.assertTrue(any("is one of" in i for i in self.found("// Guarantee: sound")))

    # an Outputs entry that contradicts the guarantee
    def test_an_enclosure_is_never_exact(self):
        found = self.found("// Guarantee: exact", "R - a capsule that contains the sum")
        self.assertTrue(any("never 'exact'" in i for i in found), found)
        self.assertEqual(self.found("// Guarantee: outer", "R - a capsule that contains the sum"), [])

    def test_an_outer_result_is_no_subset(self):
        found = self.found("// Guarantee: outer", "R - a capsule that lies in the sum")
        self.assertTrue(any("subset" in i for i in found), found)

    def test_it_follows_outputs(self):
        text = DocstringRules.GOOD.replace("//\n// Syntax:", "//\n// Guarantee: outer\n//\n// Syntax:")
        found = docstring_rules.guarantee_issues(self.PATH, text.split("\n"))
        self.assertTrue(any("follows Outputs" in i for i in found), found)

    def test_differentiability_is_not_written_by_hand(self):
        found = self.found("// Differentiable: yes")
        self.assertTrue(any("measured" in i for i in found), found)


class IntervalWording(unittest.TestCase):
    """An object of the class Interval is an interval, never a box (#380): the check of docstring_rules.py."""

    PATH = "src/sets/capsule/contains.cpp"

    def lines(self, entry):
        """The real file of the capsule's contains, its docstring with an entry for the interval I."""
        # the file of the capsule's contains, its docstring replaced by the good one with the entry
        real = docstring_rules.read_lines(self.PATH)
        doc = DocstringRules.GOOD.split("\n")[:-3]
        doc.insert(doc.index("//           tol - how far a point may lie outside; optional"), entry)
        return doc + real[layout.read_header(real, "//")[0].end:]

    def test_an_interval_entry_that_says_box_fails(self):
        # the entry of an Interval input says box in three ways
        for entry in ("//           I - a box of dimension n", "//           I - the box that the set holds",
                      "//           I - two boxes"):
            found = docstring_rules.interval_wording(self.PATH, self.lines(entry))
            self.assertTrue(any("not a box" in issue for issue in found), (entry, found))

    def test_an_interval_entry_that_says_interval_passes(self):
        lines = self.lines("//           I - an interval of dimension n")
        self.assertEqual(docstring_rules.interval_wording(self.PATH, lines), [])

    def test_a_box_stays_where_the_shape_is_meant(self):
        for entry in ("//           I - an interval in the unit box", "//           I - the box generators",
                      "//           I - the interval, `box` of the set"):
            self.assertEqual(docstring_rules.interval_wording(self.PATH, self.lines(entry)), [], entry)

    def test_an_entry_of_another_type_may_say_box(self):
        # the entry of the Tensor p says box: the rule is about the type Interval only
        lines = self.lines("//           I - an interval").copy()
        lines = [line.replace("p - points (..., N, n)", "p - points in a box (..., N, n)") for line in lines]
        self.assertEqual(docstring_rules.interval_wording(self.PATH, lines), [])

    def test_the_comment_of_a_function_that_returns_an_interval_fails(self):
        # a `///` comment above an Interval function says box
        header = ["/// The smallest box around the set.", "    Interval interval() const;"]
        found = docstring_rules.interval_wording("include/cora/sets/zonotope/zonotope.h", header)
        self.assertTrue(any("returns one" in issue for issue in found), found)
        # another type may be a box
        other = ["/// The box around the zonotope as a zonotope.", "    Zonotope box() const;"]
        self.assertEqual(docstring_rules.interval_wording("include/cora/sets/zonotope/zonotope.h", other), [])

    def test_the_folders_of_the_dynamics_are_exempt(self):
        header = ["/// The smallest box around the set.", "    Interval interval() const;"]
        self.assertEqual(docstring_rules.interval_wording("include/cora/dynamics/x/x.h", header), [])
        self.assertEqual(docstring_rules.interval_wording("src/dynamics/x/x.cpp", header), [])

    def test_a_listed_file_keeps_the_wording(self):
        # the rules of a listed file are exempt, the wording is not
        header = ["/// The smallest box around the set.", "    Interval interval() const;"]
        path = "include/cora/sets/zonotope/zonotope.h"
        listed = docstring_rules.unconverted
        try:
            docstring_rules.unconverted = lambda: {path}
            self.assertTrue(any("not a box" in issue for issue in docstring_rules.check(path, header)))
        finally:
            docstring_rules.unconverted = listed

    def test_the_tree_follows_the_wording(self):
        found = [f"{path}: {issue}" for path in docstring_rules.library_files()
                 for issue in docstring_rules.interval_wording(path, docstring_rules.read_lines(path))]
        self.assertEqual(found, [])


class ConstructorFiles(unittest.TestCase):
    """The main file of a class in a folder of several classes (layout.constructor_class): relu.cpp is ReLU's."""

    LAYER = "src/nn/layer/nonlinear/"

    def test_a_file_named_as_a_class_of_its_header_is_its_main_file(self):
        self.assertEqual(layout.constructor_class(self.LAYER + "relu.cpp"), "ReLU")
        self.assertEqual(layout.constructor_class(self.LAYER + "max_pool2d.cpp"), "MaxPool2d")

    def test_other_files_are_no_main_files(self):
        # no class of that name, a private file, and a folder of one class (its own rule)
        for path in ("src/nn/layer/pairs.cpp", "src/nn/layer/private/priv_per_channel.cpp",
                     "src/sets/zonotope/contains.cpp", "src/global/table.cpp"):
            self.assertIsNone(layout.constructor_class(path), path)

    def test_the_three_checks_read_it_as_constructors_not_as_a_function(self):
        # cos.cpp is the layer Cos, not the Tensor function cos: no counted operation, the constructors' forms
        path = self.LAYER + "cos.cpp"
        lines = docstring_rules.read_lines(path)
        self.assertEqual(syntax_forms.declared(path, lines)[0], [])
        self.assertEqual(docstring_rules.declarations(path, lines)[1], ["Cos"])
        self.assertEqual(syntax_forms.check_file(path, lines), [])

    def test_a_tensor_input_of_the_constructor_without_an_entry_fails(self):
        # the parameters come from the constructors in linear.h: W has no entry in Inputs any more
        path = "src/nn/layer/linear/linear.cpp"
        lines = [line for line in docstring_rules.read_lines(path) if not line.startswith("//           W - ")]
        found = docstring_rules.file_issues(path, lines)
        self.assertTrue(any("no entry for the tensor 'W'" in issue for issue in found), found)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
