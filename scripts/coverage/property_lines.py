"""property_lines - which lines that ARCH-COMP and VNN-COMP execute no certificate and no property test runs

The lines of an instance are those of docs/coverage/benchmarks.json and vnncomp.json, of every file
that panel (b) counts, the suggestions and the plumbing files too; only the kinds that are excluded
(coracpp-algorithms.json) are left out. The certificate tests are those of certified-lines.json
(certified_lines.py measure); the property tests are the other tests with a `PROPERTY:` or `ORACLE:`
tag, run here under gcov. Benchmarks and examples are not run.

Syntax:
          python scripts/coverage/property_lines.py run --build-dir <dir> --out <file> [--names <file>]
          python scripts/coverage/property_lines.py report <file>... [--list <file>]

Inputs:
          run - a build of the preset `coverage` with -DCORACPP_PYTHON=ON, the test programs of the
                tagged tests and the Python module built; --names runs only the ctest names (and
                tests/python files) of this file
          report - the files that `run` wrote; a line that any of them ran counts as run

Outputs:
          run - the lines run per file
          report - per category the executed lines and those run by a certificate test, a property test or neither
          --list - the lines that neither runs, as `file: ranges`

Exit code:
          run: 1 if a test failed (the lines are written); report: 0
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import benchmarks  # noqa: E402
import certified_lines  # noqa: E402
import coverage as cov  # noqa: E402


REPO = HERE.parents[1]

TAGGED = re.compile(r"^(?://|#) (?:PROPERTY|ORACLE): ", re.M)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--build-dir", default="build/coverage")
    run.add_argument("--out", required=True)
    run.add_argument("--names", help="run only these ctest names and tests/python files")
    report = sub.add_parser("report")
    report.add_argument("files", nargs="+")
    report.add_argument("--list", help="write the lines that neither runs to this file")
    args = parser.parse_args()
    if args.command == "run":
        names = Path(args.names).read_text(encoding="utf-8").split() if args.names else tagged_tests(REPO)
        return command_run(REPO, Path(args.build_dir).resolve(), names, args.out)
    return command_report(REPO, args.files, args.list)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def tagged_tests(root):
    """The ctest names of the C++ tests and the paths of the Python tests with a `PROPERTY:` or `ORACLE:`
    tag, without the certificate tests (their lines are certified-lines.json)."""
    certificates = set(certified_lines.certificate_tests(root))
    out = []
    for path in cov.test_files(Path(root)):
        relative = path.relative_to(root).as_posix()
        if path.stem.endswith("_torch") or not TAGGED.search(path.read_text(encoding="utf-8")):
            continue
        name = relative.removeprefix("tests/").removesuffix(".cpp") if path.suffix == ".cpp" else relative
        if name not in certificates:
            out.append(name)
    return out


def command_run(root, build, names, out):
    """Clears the counters of the build, runs the tests one after another, writes the lines they ran."""
    for counter in build.rglob("*.gcda"):
        counter.unlink()
    python = [n for n in names if n.endswith(".py")]
    cpp = [n for n in names if not n.endswith(".py")]
    failed = []
    if cpp:
        chosen = build / "property_tests.txt"
        chosen.write_text("\n".join(cpp) + "\n", encoding="utf-8")
        done = subprocess.run(["ctest", "--test-dir", str(build), "--tests-from-file", str(chosen), "-j", "1",
                               "--timeout", "900", "--output-on-failure"], text=True, stdout=subprocess.PIPE)
        print(done.stdout)
        failed += re.findall(r"^\s*\d+ - (\S+) \(", done.stdout, re.M)
    # the Python tests, on the module of the build
    environment = {**os.environ, "PYTHONPATH": f"{build}:{os.environ.get('PYTHONPATH', '')}",
                   "CORACPP_BUILD": str(build), "CORACPP_ENV": "none", "CORACPP_NUM_THREADS": "1"}
    for name in python:
        done = subprocess.run([sys.executable, "-m", "unittest", name], cwd=root, env=environment, text=True,
                              capture_output=True, timeout=900)
        # a module that skips itself (torch in a build without it) is no failure
        if done.returncode and "unittest.case.SkipTest" not in done.stderr:
            print(done.stderr[-3000:])
            failed.append(name)
    # the lines that the counters of all objects say ran
    notes, files = sorted(map(str, build.rglob("*.gcda"))), {}
    for start in range(0, len(notes), 100):
        text = subprocess.run(["gcov", "--json-format", "--stdout", *notes[start:start + 100]], text=True,
                              capture_output=True, cwd=build).stdout
        for name, (lines, _) in certified_lines.read_gcov(text, root).items():
            files.setdefault(name, set()).update(lines)
    data = {name: sorted(lines) for name, lines in sorted(files.items()) if lines}
    Path(out).write_text(certified_lines.dump(data), encoding="utf-8")
    print(f"property_lines: {len(names)} tests, {len(data)} files; failed: {', '.join(failed) or 'none'}")
    return 1 if failed else 0


def counted_lines(root, entries):
    """`{file: lines}` that the measured instances execute, without the files of the excluded kinds."""
    _, excluded, _ = cov.algorithms_of(root)
    union = {}
    for entry in entries:
        for name, numbers in entry.get("lines", {}).items():
            union.setdefault(name, set()).update(numbers)
    out = {}
    for name, numbers in union.items():
        tagged = cov.tags_of(Path(root), Path(root) / name, True)
        if not (cov.excluded_whatever_tags(name, excluded) or (not tagged and cov.excluded_kind(name, excluded))):
            out[name] = numbers
    return out


def code_lines(root, lines):
    """`lines` without those that are blank or a comment today: the file changed since they were measured."""
    out = {}
    for name, numbers in lines.items():
        text = (Path(root) / name).read_text(encoding="utf-8").split("\n")
        out[name] = {n for n in numbers if n <= len(text) and text[n - 1].strip() and
                     not text[n - 1].lstrip().startswith("//")}
    return out


def ranges(numbers):
    """"3-5, 9" for {3, 4, 5, 9}."""
    out, numbers = [], sorted(numbers)
    for n in numbers:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def command_report(root, files, listing):
    """The table per category, and the lines that neither kind of test runs."""
    property_run = {}
    for path in files:
        for name, numbers in cov.load_json(path).items():
            property_run.setdefault(name, set()).update(numbers)
    certificate = {name: set(entry["lines"]) for name, entry in
                   cov.load_json(Path(root) / cov.FOLDER / certified_lines.DATA)["files"].items()}
    # the instances by category, as benchmarks.py groups them
    measured = cov.load_json(Path(root) / cov.FOLDER / "benchmarks.json")["instances"]
    which = benchmarks.categories(list(measured), root)
    groups = {c: [m for k, m in measured.items() if which[k] == c] for c in benchmarks.CATEGORIES}
    groups[benchmarks.VNN] = list(cov.load_json(Path(root) / cov.FOLDER / "vnncomp.json")["instances"].values())
    groups["all"] = [m for entries in groups.values() for m in entries]
    print("| category | executed lines | certificate test | property test | neither |\n|" + "---|" * 5)
    # a line of a category once; a certificate test and a property test may both run it
    neither = {}
    for category, entries in groups.items():
        lines = code_lines(root, counted_lines(root, entries))
        total = [0, 0, 0, 0]
        for name, numbers in lines.items():
            a, b = numbers & certificate.get(name, set()), numbers & property_run.get(name, set())
            total = [t + len(x) for t, x in zip(total, (numbers, a, b, numbers - a - b), strict=True)]
            if category == "all" and numbers - a - b:
                neither[name] = numbers - a - b
        print(f"| {category} | " + " | ".join(map(str, total)) + " |")
    # the lines themselves
    text = "".join(f"{name}: {ranges(numbers)}\n" for name, numbers in sorted(neither.items()))
    if listing:
        Path(listing).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
