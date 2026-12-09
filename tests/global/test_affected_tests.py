"""test_affected_tests - checks the test selection of CI (scripts/ci/affected_tests.py) on synthetic trees.

Syntax:
          python tests/global/test_affected_tests.py

Checks:
          a changed header selects the tests that include it, directly or through other headers; a
          changed library source selects the tests of the headers it implements and what reaches
          them through private headers; the shared code, the build and CI select ALL; documentation
          selects NONE; unknown or deleted files select ALL; the libtorch runs apply to everything but
          documentation, benchmarks and scripts (the files of #196 and #203 must trigger them).

Exit code:
          0 if all checks pass, else 1.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       02-November-2026
# Last update:   09-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import sys
import unittest


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "ci"))

import affected_tests as at  # noqa: E402


class SelectionTest(unittest.TestCase):
    def test_header_selects_its_includers(self):
        self.assertEqual(pick("include/cora/cont_set/interval/interval.h"),
                         {"cont_set/interval/test_interval_plus", "conventions", "python", "install/consumer"})

    def test_header_reaches_tests_through_another_header(self):
        # rng.h is under include/cora/global: shared, so ALL
        self.assertEqual(pick("include/cora/global/rng.h"), "ALL")

    def test_source_selects_tests_of_its_header(self):
        self.assertEqual(pick("src/cont_set/zonotope/plus.cpp"),
                         {"cont_set/zonotope/test_zonotope_plus", "examples/example_zonotope_01", "conventions",
                          "python"})

    def test_private_source_is_reached_through_its_private_header(self):
        self.assertIn("cont_set/zonotope/test_zonotope_plus", pick("src/cont_set/zonotope/private/priv_sum.cpp"))
        self.assertNotIn("cont_set/interval/test_interval_plus", pick("src/cont_set/zonotope/private/priv_sum.cpp"))

    def test_a_test_selects_itself_only(self):
        self.assertEqual(pick("tests/cont_set/interval/test_interval_plus.cpp"),
                         {"cont_set/interval/test_interval_plus", "conventions"})
        self.assertEqual(pick("tests/global/test_other.py"), {"global/test_other", "conventions"})

    def test_the_backend_copies_follow_their_test(self):
        # the test and its run on eigen, not a test whose name only starts the same
        regex = at.select(["tests/cont_set/interval/test_interval_plus.cpp"], sorted(TREE), TREE.__getitem__)
        for name in ("cont_set/interval/test_interval_plus", "cont_set/interval/test_interval_plus:eigen"):
            self.assertRegex(name, regex)
        self.assertNotRegex("cont_set/interval/test_interval_plus_more", regex)

    def test_testing_header_selects_every_cpp_test(self):
        self.assertEqual(pick("tests/testing.h"), "ALL")

    def test_python_tests_select_python(self):
        self.assertEqual(pick("tests/python/test_zonotope.py"), {"python", "conventions"})

    def test_the_vnncomp_scripts_select_python(self):
        self.assertEqual(pick("examples/vnncomp/score.py"), {"python", "conventions"})

    def test_shared_code_build_and_ci_select_all(self):
        for path in ("src/global/tensor/tensor.cpp", "src/global/backend/eigen.cpp", "CMakeLists.txt",
                     "scripts/cmake/python.cmake", "CMakePresets.json", ".github/workflows/ci.yml",
                     "scripts/ci/affected_tests.py"):
            # changes to the scripts select everything
            self.assertEqual(pick(path), "ALL", path)

    def test_documentation_selects_nothing(self):
        self.assertEqual(pick("README.md", "docs/architecture.md"), "NONE")

    def test_unknown_and_deleted_files_select_all(self):
        self.assertEqual(pick("src/cont_set/zonotope/gone.cpp"), "ALL")
        self.assertEqual(pick("scripts/new_tool.py", "README.md"), "ALL")

    def test_documentation_does_not_hide_a_code_change(self):
        self.assertNotEqual(pick("README.md", "tests/cont_set/interval/test_interval_plus.cpp"), "NONE")

    def test_torch_runs_follow_everything_they_build(self):
        # the changed files of #196 (point layout) and #203 (Python conversion layer), which broke torch tests
        pr196 = ["src/global/tensor/tensor.cpp", "include/cora/global/tensor/tensor.h",
                 "src/cont_set/zonotope/plus.cpp", "tests/cont_set/zonotope/test_zonotope_plus.cpp",
                 "tests/python/test_zonotope.py", "README.md"]
        pr203 = ["src/global/python/bindings.cpp", "src/global/python/cora/__init__.py",
                 "tests/python/test_cont_set_generic.py", "docs/CONTRIBUTING.md"]
        self.assertTrue(at.needs_torch(pr196))
        self.assertTrue(at.needs_torch(pr203))
        # every kind of file the libtorch runs build or run, alone
        for path in ("src/global/python/bindings.cpp", "src/global/python/cora/_convert.py", "tests/python/test_x.py",
                     "include/cora/cont_set/zonotope/zonotope.h", "src/cont_set/zonotope/plus.cpp",
                     "tests/testing.h", "tests/global/oracle/oracle_testing.h", "CMakePresets.json",
                     "scripts/cmake/torch.cmake", "scripts/requirements-python-torch.txt", "scripts/stubs.py",
                     "scripts/run_example.py", "examples/python/example_zonotope.py", ".github/workflows/ci.yml",
                     "scripts/new_unknown_tool.sh"):
            self.assertTrue(at.needs_torch([path]), path)

    def test_torch_runs_skip_what_they_cannot_see(self):
        for changed in (["README.md", "docs/architecture.md"], ["docs/CONTRIBUTING.md"],
                        ["tests/performance/micro/b.cpp", "tests/performance/micro/CMakeLists.txt"],
                        ["docs/coverage/lines.json"], ["scripts/ci/check_format.py", "scripts/coverage/coverage.py"],
                        ["tests/global/test_layout.py"], ["examples/matlab/x.m"]):
            self.assertFalse(at.needs_torch(changed), changed)
        self.assertTrue(at.needs_torch(["README.md", "src/cont_set/zonotope/plus.cpp"]))

    def test_units_are_the_sources_that_see_a_change(self):
        # a header: every source and test that includes it, also through another header
        self.assertEqual(units("include/cora/cont_set/zonotope/zonotope.h"),
                         ["src/cont_set/zonotope/plus.cpp", "tests/cont_set/zonotope/test_zonotope_plus.cpp"])
        # a private header: its own source and the sources that include it
        self.assertEqual(units("src/cont_set/zonotope/private/priv_sum.h"),
                         ["src/cont_set/zonotope/plus.cpp", "src/cont_set/zonotope/private/priv_sum.cpp"])
        self.assertEqual(units("src/cont_set/interval/plus.cpp"), ["src/cont_set/interval/plus.cpp"])
        # documentation: none; the shared test header and an unknown file: all
        self.assertEqual(at.units(["README.md"], sorted(TREE), TREE.__getitem__), "NONE")
        self.assertEqual(at.units(["tests/testing.h"], sorted(TREE), TREE.__getitem__), "ALL")
        self.assertEqual(at.units(["src/cont_set/zonotope/gone.cpp"], sorted(TREE), TREE.__getitem__), "ALL")

    def test_changes_are_resolved_against_the_real_tree(self):
        files = at.list_files()
        self.assertIn("conventions", at.tests_of(files))
        self.assertTrue(any(name.startswith("examples/") for name in at.tests_of(files)))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def units(*changed):
    """The translation units of TREE that see the changed files, as a list."""
    return at.units(list(changed), sorted(TREE), TREE.__getitem__).split(";")


# a small tree: two sets, a private header, two tests and the Python files
TREE = {
    "include/cora/cont_set/zonotope/zonotope.h": '#include "cora/global/rng.h"\n',
    "include/cora/cont_set/interval/interval.h": "",
    "include/cora/global/rng.h": "",
    "src/cont_set/zonotope/plus.cpp": '#include "cora/cont_set/zonotope/zonotope.h"\n#include "private/priv_sum.h"\n',
    "src/cont_set/zonotope/private/priv_sum.h": "",
    "src/cont_set/zonotope/private/priv_sum.cpp": '#include "priv_sum.h"\n',
    "src/cont_set/interval/plus.cpp": '#include "cora/cont_set/interval/interval.h"\n',
    "tests/testing.h": "",
    "tests/cont_set/zonotope/test_zonotope_plus.cpp":
        '#include "cora/cont_set/zonotope/zonotope.h"\n#include "testing.h"\n',
    "tests/cont_set/interval/test_interval_plus.cpp":
        '#include "cora/cont_set/interval/interval.h"\n#include "testing.h"\n',
    "tests/global/test_coding_conventions.py": "",
    "tests/global/test_other.py": "",
    "tests/python/test_zonotope.py": "",
    "examples/vnncomp/score.py": "",
    "examples/cpp/example_zonotope_01.cpp": '#include "cora/cont_set/zonotope/zonotope.h"\n',
}


def pick(*changed):
    result = at.select(list(changed), sorted(TREE), TREE.__getitem__)
    # a selection other than ALL or NONE is a regex that matches exactly the listed names
    if result in ("ALL", "NONE"):
        return result
    prefix, suffix = "^(", ")" + at.BACKEND_COPY + "$"
    assert result.startswith(prefix) and result.endswith(suffix), result
    return set(result[len(prefix):-len(suffix)].split("|"))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
