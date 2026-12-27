"""test_affected_tests - checks the test selection of CI (scripts/ci/affected_tests.py) on synthetic trees.

Syntax:
          python tests/global/test_affected_tests.py

Checks:
          a changed header selects the tests that include it, directly or through other headers; a
          changed library source selects the tests of the headers it implements and what reaches
          them through private headers; the shared code, the build and CI select ALL; documentation
          selects NONE; unknown or deleted files select ALL; the libtorch runs apply to everything but
          documentation, benchmarks and scripts (the files of #196 and #203 must trigger them); the quick
          cut of scripts/check_local.py leaves out exactly the tests of SLOW_SECONDS or more and the
          benchmarks; the changed files are the committed, the uncommitted and the untracked ones.

Exit code:
          0 if all checks pass, else 1.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       02-November-2026
# Last update:   09-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import re
import subprocess
import sys
import tempfile
import unittest


HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts", "ci"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))

import affected_tests as at  # noqa: E402
import check_local  # noqa: E402
import find_library  # noqa: E402
import msvc_syntax  # noqa: E402


class SelectionTest(unittest.TestCase):
    def test_header_selects_its_includers(self):
        self.assertEqual(pick("include/cora/sets/interval/interval.h"),
                         {"sets/interval/test_interval_plus", "conventions", "python", "install/consumer"})

    def test_header_reaches_tests_through_another_header(self):
        # rng.h is under include/cora/global: shared, so ALL
        self.assertEqual(pick("include/cora/global/rng.h"), "ALL")

    def test_source_selects_tests_of_its_header(self):
        self.assertEqual(pick("src/sets/zonotope/plus.cpp"),
                         {"sets/zonotope/test_zonotope_plus", "examples/example_zonotope_01", "conventions",
                          "python"})

    def test_private_source_is_reached_through_its_private_header(self):
        self.assertIn("sets/zonotope/test_zonotope_plus", pick("src/sets/zonotope/private/priv_sum.cpp"))
        self.assertNotIn("sets/interval/test_interval_plus", pick("src/sets/zonotope/private/priv_sum.cpp"))

    def test_a_test_selects_itself_only(self):
        self.assertEqual(pick("tests/sets/interval/test_interval_plus.cpp"),
                         {"sets/interval/test_interval_plus", "conventions"})
        self.assertEqual(pick("tests/global/test_other.py"), {"global/test_other", "conventions"})

    def test_the_backend_copies_follow_their_test(self):
        # the test and its run on eigen, not a test whose name only starts the same
        regex = at.select(["tests/sets/interval/test_interval_plus.cpp"], sorted(TREE), TREE.__getitem__)
        for name in ("sets/interval/test_interval_plus", "sets/interval/test_interval_plus:eigen"):
            self.assertRegex(name, regex)
        self.assertNotRegex("sets/interval/test_interval_plus_more", regex)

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
        self.assertEqual(pick("src/sets/zonotope/gone.cpp"), "ALL")
        self.assertEqual(pick("scripts/new_tool.py", "README.md"), "ALL")

    def test_documentation_does_not_hide_a_code_change(self):
        self.assertNotEqual(pick("README.md", "tests/sets/interval/test_interval_plus.cpp"), "NONE")

    def test_torch_runs_follow_everything_they_build(self):
        # the changed files of #196 (point layout) and #203 (Python conversion layer), which broke torch tests
        pr196 = ["src/global/tensor/tensor.cpp", "include/cora/global/tensor/tensor.h",
                 "src/sets/zonotope/plus.cpp", "tests/sets/zonotope/test_zonotope_plus.cpp",
                 "tests/python/test_zonotope.py", "README.md"]
        pr203 = ["src/global/python/bindings.cpp", "src/global/python/cora/__init__.py",
                 "tests/python/test_cont_set_generic.py", "docs/CONTRIBUTING.md"]
        self.assertTrue(at.needs_torch(pr196))
        self.assertTrue(at.needs_torch(pr203))
        # every kind of file the libtorch runs build or run, alone
        for path in ("src/global/python/bindings.cpp", "src/global/python/cora/_convert.py", "tests/python/test_x.py",
                     "include/cora/sets/zonotope/zonotope.h", "src/sets/zonotope/plus.cpp",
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
        self.assertTrue(at.needs_torch(["README.md", "src/sets/zonotope/plus.cpp"]))

    def test_units_are_the_sources_that_see_a_change(self):
        # a header: every source and test that includes it, also through another header
        self.assertEqual(units("include/cora/sets/zonotope/zonotope.h"),
                         ["src/sets/zonotope/plus.cpp", "tests/sets/zonotope/test_zonotope_plus.cpp"])
        # a private header: its own source and the sources that include it
        self.assertEqual(units("src/sets/zonotope/private/priv_sum.h"),
                         ["src/sets/zonotope/plus.cpp", "src/sets/zonotope/private/priv_sum.cpp"])
        # a source without a header that others include: itself alone
        self.assertEqual(units("src/sets/interval/plus.cpp"), ["src/sets/interval/plus.cpp"])
        # documentation: none; the shared test header and an unknown file: all
        self.assertEqual(at.units(["README.md"], sorted(TREE), TREE.__getitem__), "NONE")
        self.assertEqual(at.units(["tests/testing.h"], sorted(TREE), TREE.__getitem__), "ALL")
        # a deleted source is unknown to the tree
        self.assertEqual(at.units(["src/sets/zonotope/gone.cpp"], sorted(TREE), TREE.__getitem__), "ALL")

    # the real tree has the conventions test and the examples among its tests
    def test_changes_are_resolved_against_the_real_tree(self):
        files = at.list_files()
        self.assertIn("conventions", at.tests_of(files))
        self.assertTrue(any(name.startswith("examples/") for name in at.tests_of(files)))


class QuickCutTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.times = os.path.join(self.dir.name, "times.txt")
        with open(self.times, "w", encoding="utf-8") as handle:
            handle.write("# seconds and ctest name\n9.9 a/test_fast\n10.0 a/test_slow\n155.3 conventions\n"
                         "12.5 global/oracle/test_lean_x:eigen\n0.1 a/test_slow_not\n")

    def tearDown(self):
        self.dir.cleanup()

    # the times file lists seconds and a ctest name; 10 s or more is slow
    def test_the_slow_tests_are_those_of_ten_seconds_or_more(self):
        self.assertEqual(at.slow_tests(self.times), ["a/test_slow", "conventions", "global/oracle/test_lean_x:eigen"])

    def test_the_exclusion_regex_matches_exactly_the_slow_tests(self):
        regex = at.slow_regex(self.times)
        for name in ("a/test_slow", "conventions", "global/oracle/test_lean_x:eigen"):
            self.assertRegex(name, regex)
        for name in ("a/test_fast", "a/test_slow_not", "xconventions", "global/oracle/test_lean_x"):
            self.assertNotRegex(name, regex)

    # a limit above every time leaves a regex that matches no test name
    def test_no_slow_test_excludes_nothing(self):
        self.assertEqual(at.slow_regex(self.times, 1000.0), "^$")
        self.assertIsNone(re.match(at.slow_regex(self.times, 1000.0), "a/test_fast"))

    def test_the_real_times_file_has_slow_tests_and_the_constant_is_ten(self):
        self.assertEqual(at.SLOW_SECONDS, 10.0)
        self.assertIn("conventions", at.slow_tests())

    def test_the_quick_command_selects_and_excludes(self):
        # the selection goes to -R, the benchmark label away with -LE, the slow tests away with -E
        command = check_local.quick_command("^(a|b)$", "build/x")
        self.assertEqual(command[command.index("-R") + 1], "^(a|b)$")
        self.assertEqual(command[command.index("-LE") + 1], "benchmark")
        self.assertEqual(command[command.index("-E") + 1], at.slow_regex())
        # ALL runs every test but the slow ones
        self.assertNotIn("-R", check_local.quick_command("ALL", "build/x"))


class ChangedSinceTest(unittest.TestCase):
    """The files of a change: committed, uncommitted, untracked and deleted ones, in a throwaway repository."""

    def test_committed_uncommitted_untracked_and_deleted_files_count(self):
        with tempfile.TemporaryDirectory() as root:
            def git(*args):
                subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                               capture_output=True)

            def write(name, text):
                with open(os.path.join(root, name), "w", encoding="utf-8") as handle:
                    handle.write(text)

            # a base commit on main, then a branch with a commit of its own
            git("init", "-q", "-b", "main")
            for name in ("base.cpp", "gone.cpp", "edited.cpp"):
                write(name, "int a;\n")
            git("add", ".")
            git("commit", "-q", "-m", "base")
            git("checkout", "-q", "-b", "work")
            write("committed.cpp", "int b;\n")
            git("add", "committed.cpp")
            git("commit", "-q", "-m", "work")
            # the working tree now differs from the commit in three ways: edited, untracked, deleted
            write("edited.cpp", "int c;\n")  # tracked, not committed
            write("untracked.cpp", "int d;\n")
            # a file removed from the working tree still counts as changed (the selection then runs ALL)
            os.remove(os.path.join(root, "gone.cpp"))
            # changed_since asks git in ROOT, which is the throwaway repository for this call
            old, at.ROOT = at.ROOT, root
            try:
                self.assertEqual(at.changed_since("main"), ["committed.cpp", "edited.cpp", "gone.cpp", "untracked.cpp"])
                self.assertEqual(at.changed_since("work"), ["edited.cpp", "gone.cpp", "untracked.cpp"])
            finally:
                at.ROOT = old


class FindLibraryTest(unittest.TestCase):
    # the library of an earlier run: never one of a fork, whose pull request can upload anything
    def test_only_this_repository_and_what_is_still_stored(self):
        fork = {"expired": False, "workflow_run": {"id": 1, "repository_id": 7, "head_repository_id": 8}}
        gone = {"expired": True, "workflow_run": {"id": 2, "repository_id": 7, "head_repository_id": 7}}
        mine = {"expired": False, "workflow_run": {"id": 3, "repository_id": 7, "head_repository_id": 7}}
        self.assertEqual(find_library.usable_run([fork, gone, mine]), 3)
        # a run that says nothing about its origin is not used either
        self.assertIsNone(find_library.usable_run([fork, gone, {"expired": False, "workflow_run": {"id": 4}}]))


class ShadowCommandTest(unittest.TestCase):
    # a ccache launcher word, -c and -o x are dropped; syntax-only flags are added
    def test_the_compile_command_becomes_a_syntax_only_run(self):
        entry = {"command": "/usr/bin/ccache g++ -DX=1 -Iinc -O2 -c src/a.cpp -o a.o"}
        self.assertEqual(check_local.syntax_command(entry),
                         ["g++", "-DX=1", "-Iinc", "-O2", "src/a.cpp", "-fsyntax-only", "-Wshadow", "-Wno-error"])
        # the same from a list of arguments
        entry = {"arguments": ["g++", "-c", "a.cpp", "-o", "a.o"]}
        self.assertEqual(check_local.syntax_command(entry),
                         ["g++", "a.cpp", "-fsyntax-only", "-Wshadow", "-Wno-error"])

    def test_the_syntax_check_of_cl_writes_nothing(self):
        command = (r"C:\x\sccache.exe C:\VS\cl.exe /nologo /TP -ID:\a\include /W4 "
                   r"/WX /FoCMakeFiles\a.obj /FdCMakeFiles\ /FS -c D:\a\a.cpp")
        self.assertEqual(msvc_syntax.syntax_command(command),
                         r"C:\VS\cl.exe /nologo /TP -ID:\a\include /W4 /WX D:\a\a.cpp /Zs")
        # the warning counts, not the line that calls it an error
        output = "a.cpp\na.cpp(2): error C2220: a warning is an error\na.cpp(2): warning C4267: 'x': size_t to int\n"
        self.assertEqual(msvc_syntax.problems(output), ["a.cpp(2): warning C4267: 'x': size_t to int"])

    def test_only_a_member_shadow_counts(self):
        output = "a.cpp:3:5: warning: declaration of 'x' shadows a member of 'this' [-Wshadow]\n" \
                 "a.cpp:9:5: warning: declaration of 'y' shadows a previous local [-Wshadow]\n"
        self.assertEqual(check_local.shadowing(output), [output.split("\n")[0]])

    def test_only_the_changed_files_count(self):
        root = check_local.ROOT
        mine = f"{root}/src/a.cpp:3:5: warning: declaration of 'x' shadows a member of 'this' [-Wshadow]"
        other = f"{root}/include/b.h:1:5: warning: declaration of 'y' shadows a member of 'this' [-Wshadow]"
        self.assertEqual(check_local.shadowing(mine + "\n" + other, {"src/a.cpp"}), [mine])
        self.assertEqual(check_local.shadowing(other, {"src/a.cpp"}), [])

    def test_a_narrowing_counts_in_the_changed_files_an_error_anywhere(self):
        # a warning in a changed file, one in an untouched header, and an error outside the repository
        root = check_local.ROOT
        mine = f"{root}/src/a.cpp:3:5: warning: loses precision [clang-diagnostic-shorten-64-to-32]"
        other = f"{root}/include/b.h:1:5: warning: loses precision [clang-diagnostic-shorten-64-to-32]"
        error = "/usr/include/c.h:1:5: error: 'd.h' file not found [clang-diagnostic-error]"
        self.assertEqual(check_local.narrowed("\n".join([mine, other, error]), {"src/a.cpp"}), [mine, error])


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def units(*changed):
    """The translation units of TREE that see the changed files, as a list."""
    return at.units(list(changed), sorted(TREE), TREE.__getitem__).split(";")


# a small tree: two sets, a private header, two tests and the Python files
TREE = {
    "include/cora/sets/zonotope/zonotope.h": '#include "cora/global/rng.h"\n',
    "include/cora/sets/interval/interval.h": "",
    "include/cora/global/rng.h": "",
    "src/sets/zonotope/plus.cpp": '#include "cora/sets/zonotope/zonotope.h"\n#include "private/priv_sum.h"\n',
    "src/sets/zonotope/private/priv_sum.h": "",
    "src/sets/zonotope/private/priv_sum.cpp": '#include "priv_sum.h"\n',
    "src/sets/interval/plus.cpp": '#include "cora/sets/interval/interval.h"\n',
    "tests/testing.h": "",
    "tests/sets/zonotope/test_zonotope_plus.cpp":
        '#include "cora/sets/zonotope/zonotope.h"\n#include "testing.h"\n',
    "tests/sets/interval/test_interval_plus.cpp":
        '#include "cora/sets/interval/interval.h"\n#include "testing.h"\n',
    "tests/global/test_coding_conventions.py": "",
    "tests/global/test_other.py": "",
    "tests/python/test_zonotope.py": "",
    "examples/vnncomp/score.py": "",
    "examples/cpp/example_zonotope_01.cpp": '#include "cora/sets/zonotope/zonotope.h"\n',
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
