"""check_local - the one local check before a push: CI's checks, the quick tests, clang-tidy, MSVC shadowing

Syntax:
          python scripts/check_local.py [--base REV] [--build DIR] [--full] [--coverage] [--skip STEP]...
          python scripts/check_local.py --only checks      the checks of CI's `checks` job alone (git pre-push hook)

Steps:
          checks    the commands of scripts/ci/checks.txt, the list that .github/workflows/ci.yml runs too
          tests     the tests the change affects (scripts/ci/affected_tests.py, committed, uncommitted and
                    untracked files against --base) without the tests of SLOW_SECONDS or more and the label
                    `benchmark`; --full: the whole selection
          tidy      clang-tidy on the changed sources, whole files (check_quality.py tidy)
          narrowing the changed sources with clang's warnings for an integer that silently becomes a shorter one or a
                    floating-point number: errors on Windows CI (C4267, C4244), the most frequent reason there
          shadow    the changed .cpp files with -fsyntax-only -Wshadow: "shadows a member" is an error on Windows CI
          coverage  only with --coverage: the lines the change adds (lines.py changed) and the global
                    floors of the nightly (lines.py ratchet, #560)

Options:
          --skip STEP skips a step (or one named check of `checks`); --only STEP runs just that step.
          --build DIR is the build with compile_commands.json and the tests (default build/python, the preset
          `python`); --coverage-build DIR a build of the preset `coverage` (default build/coverage).

Output:
          one line per step, OK or FAIL with the output of what failed. A missing tool or build folder is a
          FAIL with the command that fixes it, never a silent pass. What only CI runs: the full suite, the
          other platforms (docs/CONTRIBUTING.md, "Before you push").

Exit code:
          0 if every step ran and passed, else 1.
"""

# Authors:       Claude Sonnet 5.5
# Written:       13-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

# the standard library first, then the helpers of scripts/ci that the steps share
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ci"))

# the helpers of scripts/ci sit beside this script's own folder
import affected_tests  # noqa: E402  (the test selection, the changed files, the slow tests)
import check_quality  # noqa: E402  (the changed sources of the tidy and shadow steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", default="origin/main", help="the revision the change is measured from")
    parser.add_argument("--build", default="build/python", help="the build with compile_commands.json and the tests")
    parser.add_argument("--coverage-build", default="build/coverage", help="a build of the preset `coverage`")
    parser.add_argument("--full", action="store_true", help="the tests: the whole selection, slow ones included")
    parser.add_argument("--coverage", action="store_true", help="also the line coverage of the change")
    parser.add_argument("--skip", action="append", default=[], metavar="STEP", help=f"one of {', '.join(STEPS)}")
    parser.add_argument("--only", metavar="STEP", help="run just this step")
    parser.add_argument("-j", "--jobs", type=int, default=default_jobs())
    args = parser.parse_args()
    # the steps in order: --only picks one, the coverage step needs --coverage
    steps = [args.only] if args.only else [s for s in STEPS if s != "coverage" or args.coverage]
    if any(s not in STEPS for s in steps):
        parser.error(f"--only is one of {', '.join(STEPS)}")
    # every step prints its results; the first failing one ends the run
    failed = False
    for name in steps:
        if name in args.skip:
            print(f"SKIP {name}")
            continue
        started = time.time()
        results = STEPS[name](args)
        for label, ok, output in results:
            print(f"{'OK  ' if ok else 'FAIL'} {label}")
            if not ok:
                print(indent(output))
        print(f"     {name}: {time.time() - started:.0f} s")
        if not all(ok for _, ok, _ in results):
            failed = True
            break  # a later step builds on a clean earlier one
    print("check_local: " + ("FAILED" if failed else "all steps passed"))
    return 1 if failed else 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

ROOT = affected_tests.ROOT

CHECKS = os.path.join(ROOT, "scripts", "ci", "checks.txt")

# clang's names of the conversions that MSVC reports as C4267 and C4244
NARROWING = ("shorten-64-to-32", "implicit-int-float-conversion")

PYTHON_BUILD_HINT = "cmake --preset python && cmake --build build/python --target generated_docs"


def default_jobs():
    """The parallelism: CMAKE_BUILD_PARALLEL_LEVEL, else the CPUs up to 16 (a container reports every host CPU)."""
    return int(os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", min(os.cpu_count() or 1, 16)))


def indent(text):
    return "\n".join("    " + line for line in text.rstrip().split("\n")[-60:])


def library_path(on):
    """The environment with the libraries of the running Python's environment on LD_LIBRARY_PATH (the tests
    run against its libstdc++, as scripts/with_env.sh does) or, `on` False, without LD_LIBRARY_PATH (clang
    must not load them)."""
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    if on and os.path.isdir(os.path.join(sys.prefix, "lib")):
        env["LD_LIBRARY_PATH"] = os.path.join(sys.prefix, "lib")
    return env


def run(command, cwd=ROOT, env=None):
    """(ok, output) of a command; a command that does not start is a failure with the reason."""
    try:
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, env=env)
    except OSError as error:
        return False, f"{command[0]}: {error}"
    return done.returncode == 0, (done.stdout + done.stderr)


def read_checks(path=CHECKS):
    """[(name, command)] of the checks file: `name | command` per line, # comments."""
    checks = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip() and not line.startswith("#"):
                name, command = (part.strip() for part in line.split("|", 1))
                checks.append((name, command))
    return checks


def check_command(command, base):
    """The argument list of a line of checks.txt: {base} filled in, `python3` the running interpreter."""
    words = shlex.split(command.replace("{base}", base))
    return [sys.executable if words[0] == "python3" else words[0], *words[1:]]


def step_checks(args):
    """The checks of CI's `checks` job, in parallel; one result per check."""
    checks = [(n, c) for n, c in read_checks() if n not in args.skip]

    def one(entry):
        name, command = entry
        ok, output = run(check_command(command, args.base))
        return name, ok, output

    with ThreadPoolExecutor(min(4, len(checks)) or 1) as pool:
        return list(pool.map(one, checks))


def missing_build(build, hint):
    """A failure result for a build folder without compile_commands.json, or None."""
    database = os.path.join(ROOT, build, "compile_commands.json")
    if os.path.exists(database):
        return None
    return [("build", False, f"{database} is missing; configure and build first:\n{hint}")]


def quick_command(selection, build):
    """The ctest command of the quick tests: the selection, without the slow tests and the benchmarks."""
    command = ["ctest", "--test-dir", build, "--output-on-failure", "-j", str(default_jobs()), "-LE", "benchmark"]
    if selection != "ALL":
        command += ["-R", selection]
    return command + ["-E", affected_tests.slow_regex()]


def quick_selection(base):
    """(the selection of affected_tests.py for the files changed since base, those files)."""
    changed = affected_tests.changed_since(base)
    files = affected_tests.list_files()

    def read(name):
        with open(os.path.join(ROOT, name), encoding="utf-8", errors="replace") as handle:
            return handle.read()

    return affected_tests.select(changed, files, read), changed


def step_tests(args):
    """Builds the tests, then runs the affected ones that take less than SLOW_SECONDS (--full: all)."""
    if (missing := missing_build(args.build, PYTHON_BUILD_HINT)) is not None:
        return missing
    if shutil.which("ctest") is None or shutil.which("cmake") is None:
        return [("tests", False, "cmake or ctest not found; scripts/setup_local.sh installs them")]
    selection, changed = quick_selection(args.base)
    if selection == "NONE":
        return [(f"tests: none affected by {len(changed)} changed files", True, "")]
    built, output = run(["cmake", "--build", args.build, "-j", str(args.jobs)])
    if not built:
        return [("tests: build", False, output)]
    command = quick_command(selection, args.build)
    if args.full:
        command = command[:command.index("-E")]  # the whole selection, slow tests included
    ok, output = run(command, env=library_path(True))
    slow = f"{affected_tests.SLOW_SECONDS:.0f} s"
    shown = "all affected tests (--full)" if args.full else f"quick tests (without those of {slow} or more)"
    return [(f"tests: {shown}", ok, output)]


def omp_folder():
    """A temporary folder that holds only GCC's omp.h, for `-isystem`, or None if GCC has none.
    Never GCC's whole include folder: clang aborts on its intrinsics headers and reports nothing."""
    gcc = shutil.which("gcc")
    if gcc is None:
        return None
    path = subprocess.run([gcc, "-print-file-name=include/omp.h"], capture_output=True, text=True).stdout.strip()
    if not os.path.isabs(path) or not os.path.exists(path):
        return None
    folder = tempfile.mkdtemp(prefix="check-local-omp-")
    os.symlink(path, os.path.join(folder, "omp.h"))
    return folder


def step_tidy(args):
    """clang-tidy on the changed sources, whole files, as the merge queue does."""
    if (missing := missing_build(args.build, PYTHON_BUILD_HINT)) is not None:
        return missing
    if shutil.which("clang-tidy") is None:
        return [("tidy", False, f"clang-tidy not found; {check_quality.INSTALL}")]
    folder = omp_folder()
    command = [sys.executable, os.path.join(ROOT, "scripts", "ci", "check_quality.py"), "tidy", "--base", args.base,
               "--build-dir", os.path.join(ROOT, args.build), "-j", str(args.jobs)]
    try:
        ok, output = run(command + (["--isystem", folder] if folder else []), env=library_path(False))
    finally:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
    return [("tidy", ok, output)]


def step_narrowing(args):
    """The changed sources with clang's warnings for the conversions that MSVC's C4267 and C4244 report; a warning
    in a changed file fails."""
    if (missing := missing_build(args.build, PYTHON_BUILD_HINT)) is not None:
        return missing
    if shutil.which("clang-tidy") is None:
        return [("narrowing", False, f"clang-tidy not found; {check_quality.INSTALL}")]
    changed = [f for f in affected_tests.changed_since(args.base) if f.endswith(check_quality.CPP)]
    build = os.path.join(ROOT, args.build)
    units = check_quality.tidy_units(changed, False,
                                     check_quality.translation_units(os.path.join(build, "compile_commands.json")))
    folder = omp_folder()
    # clang-tidy refuses to run on compiler warnings alone: one cheap check of its own comes along
    command = ["clang-tidy", "-p", build, "--quiet", "--warnings-as-errors=",
               "--checks=-*,bugprone-swapped-arguments," + ",".join(f"clang-diagnostic-{w}" for w in NARROWING),
               *([f"--extra-arg=-isystem{folder}"] if folder else []), "--extra-arg=-fno-openmp",
               "--extra-arg=-Wno-error",
               *[f"--extra-arg=-W{w}" for w in NARROWING]]

    def one(unit):
        return run([*command, unit], env=library_path(False))[1]

    try:
        with ThreadPoolExecutor(args.jobs) as pool:
            found = {line for output in pool.map(one, units) for line in narrowed(output, set(changed))}
    finally:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
    return [(f"narrowing: {len(units)} files", not found, "\n".join(sorted(found)))]


def syntax_command(entry):
    """The compile command of a compile_commands.json entry as a syntax-only run with -Wshadow: no -c, no
    `-o x`, no ccache launcher word."""
    words = entry["arguments"] if "arguments" in entry else shlex.split(entry["command"])
    out, skip = [], False
    for index, word in enumerate(words):
        if skip:
            skip = False
        elif word == "-o":
            skip = True
        elif word != "-c" and not (index == 0 and os.path.basename(word) in ("ccache", "sccache")):
            out.append(word)
    return out + ["-fsyntax-only", "-Wshadow", "-Wno-error"]


def shadowing(output, files=None):
    """The warnings of a compiler's output that say a name hides a member (MSVC's C4458); with `files`
    (relative to ROOT), only those that point into one of them."""
    return in_files([line for line in output.split("\n") if "shadows a member" in line], files)


def narrowed(output, files=None):
    """The warnings of clang's output about a silent narrowing (NARROWING), with `files` only those that point
    into one of them, and every error: after one clang no longer looks."""
    lines = output.split("\n")
    marks = [f"clang-diagnostic-{w}" for w in NARROWING]
    return (in_files([line for line in lines if any(m in line for m in marks)], files)
            + [line for line in lines if "[clang-diagnostic-error" in line])


def in_files(found, files):
    """The lines `<path>:<line>:<column>: ...` that point into one of `files` (None: all lines)."""
    if files is None:
        return found
    # the path ends at the ":<line>:<column>:" (a Windows path has a drive colon before it)
    paths = [re.match(r"(.*?):\d+:\d+:", line) for line in found]
    return [line for line, path in zip(found, paths, strict=True)
            if path and os.path.relpath(path.group(1), ROOT).replace(os.sep, "/") in files]


def step_shadow(args):
    """The changed sources, compiled for syntax only with -Wshadow; a "shadows a member" warning in a changed file
    fails (the warnings of files the change leaves alone are not this change's)."""
    if (missing := missing_build(args.build, PYTHON_BUILD_HINT)) is not None:
        return missing
    database = os.path.join(ROOT, args.build, "compile_commands.json")
    with open(database, encoding="utf-8") as handle:
        entries = json.load(handle)
    changed = [f for f in affected_tests.changed_since(args.base) if f.endswith(check_quality.CPP)]
    units = check_quality.tidy_units(changed, False, check_quality.translation_units(database))
    by_file = {os.path.relpath(e["file"], ROOT).replace(os.sep, "/"): e for e in entries}

    def one(unit):
        entry = by_file[unit]
        return run(syntax_command(entry), cwd=entry["directory"], env=library_path(False))[1]

    with ThreadPoolExecutor(args.jobs) as pool:
        found = [line for output in pool.map(one, units) for line in shadowing(output, set(changed))]
    return [(f"shadow: {len(units)} files", not found, "\n".join(sorted(set(found))))]


def coverage_global(args, measured):
    """The global floors of #560 (the library 90%, the library without the oracle client 90% by the unit suite,
    each file 70% but the listed exceptions) on the measured suites, [(label, ok, output)]: lines.py ratchet,
    the nightly's check. The suites are measured on the whole build anyway, so this costs no more time."""
    lines = [sys.executable, os.path.join(ROOT, "scripts", "coverage", "lines.py")]
    ok, output = run([*lines, "ratchet", *measured])
    return [("coverage: the global floors (nightly)", ok, output)]


def step_coverage(args):
    """The lines the change adds, measured on the build of the preset `coverage`: lines.py changed, with the
    same limits as CI (90% of the added lines or at most 3 not covered); then the global floors."""
    build = os.path.join(ROOT, args.coverage_build)
    if not os.path.isdir(build):
        return [("coverage", False, f"{build} is missing; build the preset first:\n"
                                    "cmake --preset coverage && cmake --build build/coverage")]
    if shutil.which("gcov") is None:
        return [("coverage", False, "gcov not found; it comes with GCC")]
    # each suite is measured on the whole build; the lines of both are then held against the change
    lines = [sys.executable, os.path.join(ROOT, "scripts", "coverage", "lines.py")]
    out = tempfile.mkdtemp(prefix="check-local-cov-")
    try:
        measured = []
        for suite in ("unit", "oracle"):
            target = os.path.join(out, suite + ".json")
            ok, output = run([*lines, "run", "--build-dir", build, "--suite", suite, "--out", target,
                              "--jobs", str(args.jobs)])
            if not ok:
                return [(f"coverage: run {suite}", False, output)]
            measured.append(target)
        ok, output = run([*lines, "changed", *measured, "--base", args.base])
        return [("coverage: the lines the change adds", ok, output)] + coverage_global(args, measured)
    finally:
        shutil.rmtree(out, ignore_errors=True)


STEPS = {"checks": step_checks, "tests": step_tests, "tidy": step_tidy, "narrowing": step_narrowing,
         "shadow": step_shadow, "coverage": step_coverage}


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
