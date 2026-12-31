"""certified_lines - which source lines the certificate tests run, and which functions have an open known miss

A counted line is certified if
  1. a CORALean theorem covers its function (its rows are `oracle` in status.json),
  2. a bit-exact certificate test on the lean backend, whose oracle operations are all proven, executes it,
  3. its function has no open known miss: a deliberate error that these tests run over without failing.
This file measures 2 and reads 3; `benchmarks.line_counts` applies the rule to the lines of the benchmarks.
The deliberate errors are in docs/coverage/mutations/*.jsonl, one object per line: "id", "file", "function",
"old" (text that occurs once in the file), "new", "tests" (ctest names), "what", "reason" and "verdict": K a
test fails, B run and not noticed (an open miss), G run by no certificate test, S harmless, for the reason
given. replay.py tests these verdicts. An error counts as caught (K) only by a certificate test; an error in a
refusal of inputs is marked "input_check": true, and any test may catch it.

Syntax:
          python scripts/coverage/certified_lines.py measure --build-dir <dir> [--jobs N]
          python scripts/coverage/certified_lines.py check [--fresh]

Inputs:
          measure - a build of the preset `coverage` with the oracle tests; runs their lean passes (hours)
          check - the committed files only (seconds); --fresh also asks that no measured file has changed since,
                  which numbers for a paper need

Writes:
          docs/coverage/certified-lines.json: per file its hash, the lines run and the ranges of its functions

Exit code:
          0 if all holds, else 1 with what differs: a test that failed, a file changed since the measurement,
          an error whose text is not found exactly once.
"""

# Authors:       Claude Opus 5.6
# Written:       24-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import coverage as cov  # noqa: E402


REPO = HERE.parents[1]
DATA = "certified-lines.json"
VERDICTS = ("K", "B", "G", "S")
# the lists of deliberate errors by topic, and what an independent random sample found unnoticed
LISTS = ("A", "B", "C", "nn", "fresh", "gaps", "nan")
# the tests that compare with CORALean bit for bit
CERTIFICATE_TESTS = "global/oracle/test_lean_"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("measure")
    run.add_argument("--build-dir", default="build/coverage")
    run.add_argument("--jobs", type=int, default=4)
    sub.add_parser("check").add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if args.command == "measure":
        return command_measure(REPO, Path(args.build_dir).resolve(), args.jobs)
    problems = check(REPO) + (changed_files(REPO) if args.fresh else [])
    print("\n".join(problems) or "certified_lines: ok")
    return 1 if problems else 0


class Evidence:
    """What the certificate tests say about single lines: `state(file, line)` is "certified", "not_run"
    or "open_miss"."""

    def __init__(self, files, misses):
        self.run = {name: set(entry["lines"]) for name, entry in files.items()}
        # the whole function of an open miss, by file
        self.missed = {}
        for name, line in misses:
            start, end = function_of(files.get(name, {}).get("functions", []), line)
            self.missed.setdefault(name, set()).update(range(start, end + 1))

    def state(self, name, line):
        if line not in self.run.get(name, ()):
            return "not_run"
        return "open_miss" if line in self.missed.get(name, ()) else "certified"


def load(root):
    """The evidence of the committed files, or None before the first measurement. A list that does not hold
    is refused: a miss that is not read would raise the share."""
    data = cov.load_json(Path(root) / cov.FOLDER / DATA)
    if not data:
        return None
    if problems := check(root):
        raise ValueError("the deliberate errors do not hold:\n" + "\n".join(problems))
    return Evidence(data["files"], open_misses(root, mutations(root)))


def function_of(ranges, line):
    """The outermost function around a line (a lambda belongs to the function it is written in); the line
    itself if no function holds it."""
    around = [(start, end) for start, end in ranges if start <= line <= end]
    return (min(s for s, _ in around), max(e for _, e in around)) if around else (line, line)


def mutations(root):
    """The deliberate errors of docs/coverage/mutations/*.jsonl."""
    entries = []
    for path in sorted((Path(root) / cov.FOLDER / "mutations").glob("*.jsonl")):
        entries += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return entries


def place_of(root, entry):
    """The line at which the text of a deliberate error starts to differ, or None if it is not there once."""
    path = Path(root) / entry["file"]
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    if not entry["old"] or text.count(entry["old"]) != 1:
        return None
    # `old` may begin with lines of context, which can belong to the function before
    same = len(os.path.commonprefix([entry["old"], entry["new"]]))
    return text.count("\n", 0, text.index(entry["old"]) + min(same, len(entry["old"]) - 1)) + 1


def open_misses(root, entries):
    """`[(file, line)]` of the errors that the certificate tests do not notice."""
    return [(e["file"], place_of(root, e)) for e in entries if e["verdict"] == "B" and place_of(root, e)]


def changed_files(root):
    """The files whose lines were measured on another state of the sources."""
    files = cov.load_json(Path(root) / cov.FOLDER / DATA).get("files", {})
    return [f"{name}: changed since the certificate tests were measured" for name, entry in files.items()
            if not (Path(root) / name).is_file() or digest(Path(root) / name) != entry["sha256"]]


def check(root):
    """What does not hold in the lists of deliberate errors, as lines of text."""
    folder = Path(root) / cov.FOLDER / "mutations"
    problems = [f"{name}.jsonl: missing or empty" for name in LISTS
                if not (folder / f"{name}.jsonl").is_file() or not (folder / f"{name}.jsonl").stat().st_size]
    seen = set()
    for e in mutations(root):
        if e["id"] in seen:
            problems.append(f"{e['id']}: used twice")
        seen.add(e["id"])
        if e["verdict"] not in VERDICTS:
            problems.append(f"{e['id']}: verdict {e['verdict']}, expected one of {', '.join(VERDICTS)}")
        # a caught error names the tests that catch it, one of them a certificate test
        if e["verdict"] == "K" and not e["tests"]:
            problems.append(f"{e['id']}: caught, but by no test")
        elif e["verdict"] == "K" and not e.get("input_check") and not any(map(is_certificate_test, e["tests"])):
            problems.append(f"{e['id']}: caught, but by no certificate test ({CERTIFICATE_TESTS}*)")
        problems += [f"{e['id']}: there is no test {t}" for t in e["tests"]
                     if not (Path(root) / "tests" / (t.split(":")[0] + ".cpp")).is_file()]
        if e["verdict"] == "S" and not e.get("reason"):
            problems.append(f"{e['id']}: harmless without a reason")
        if place_of(root, e) is None:
            problems.append(f"{e['id']}: its text is not exactly once in {e['file']}")
    return problems


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def is_certificate_test(name):
    """Whether the ctest name is that of a certificate test."""
    return name.startswith(CERTIFICATE_TESTS)


def digest(path):
    """The hash of a source file, the same for both kinds of line ends."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def certificate_tests(root):
    """The ctest names of the lean passes of the C++ tests whose oracle operations are all proven."""
    tests = cov.load_json(Path(root) / cov.FOLDER / "certificates.json")["tests"]
    return sorted(name.removeprefix("tests/").removesuffix(".cpp") for name, entry in tests.items()
                  if entry["certified"] and name.endswith(".cpp"))


def read_gcov(text, root):
    """`{file: (lines run, {(start, end) of a function})}` of `gcov --json-format --stdout` documents."""
    decoder, position, files = json.JSONDecoder(), 0, {}
    root = Path(root).resolve()
    while (position := text.find("{", position)) >= 0:
        document, position = decoder.raw_decode(text, position)
        base = Path(document.get("current_working_directory", "."))
        for entry in document.get("files", []):
            path = (base / entry["file"]).resolve()
            if not path.is_relative_to(root):
                continue
            name = path.relative_to(root).as_posix()
            if not name.startswith(("src/", "include/")):
                continue
            lines, functions = files.setdefault(name, (set(), set()))
            lines.update(x["line_number"] for x in entry.get("lines", []) if x.get("count", 0) > 0)
            functions.update((f["start_line"], f["end_line"]) for f in entry.get("functions", []))
    return files


def dump(data):
    """The text of the measurement file: one line per list of numbers."""
    return re.sub(r"\[[\d,\s\[\]]*\]", lambda m: re.sub(r"\s+", " ", m.group(0)), json.dumps(data, indent=1)) + "\n"


def command_measure(root, build, jobs):
    """Runs the lean passes under gcov and writes what they executed; nothing if one of them fails."""
    tests = certificate_tests(root)
    # a build without libtorch has neither the tests ending in _torch nor the files that they are for
    if "CORACPP_TORCH:STRING=OFF" in (build / "CMakeCache.txt").read_text(encoding="utf-8"):
        left_out = [name for name in tests if name.endswith("_torch")]
        tests = [name for name in tests if name not in left_out]
        print("certified_lines: no libtorch in this build, left out:", *left_out)
    for counter in build.rglob("*.gcda"):
        counter.unlink()
    with tempfile.TemporaryDirectory() as folder:
        names = Path(folder) / "tests.txt"
        names.write_text("\n".join(tests) + "\n", encoding="utf-8")
        # an operation that the oracle does not serve fails its test instead of skipping it
        environment = {**os.environ, "CORACPP_REQUIRE_ORACLE": "1"}
        done = subprocess.run(["ctest", "--test-dir", str(build), "--tests-from-file", str(names), "-j", str(jobs),
                               "--output-on-failure"], text=True, stdout=subprocess.PIPE, env=environment)
    print(done.stdout[-4000:])
    ran = re.search(r"tests (?:passed|failed) out of (\d+)$", done.stdout, re.M)
    if done.returncode or not ran or int(ran.group(1)) != len(tests) or "(Skipped)" in done.stdout:
        print(f"certified_lines: not all of the {len(tests)} certificate tests passed; nothing written")
        return 1
    # the counters of all objects, a hundred at a time
    notes, files = sorted(map(str, build.rglob("*.gcda"))), {}
    for start in range(0, len(notes), 100):
        out = subprocess.run(["gcov", "--json-format", "--stdout", *notes[start:start + 100]], text=True,
                             capture_output=True, cwd=build).stdout
        for name, (lines, functions) in read_gcov(out, root).items():
            known = files.setdefault(name, (set(), set()))
            known[0].update(lines)
            known[1].update(functions)
    data = {"tests": len(tests), "files": {
        name: {"sha256": digest(root / name), "lines": sorted(lines), "functions": sorted(functions)}
        for name, (lines, functions) in sorted(files.items()) if lines}}
    (root / cov.FOLDER / DATA).write_text(dump(data), encoding="utf-8")
    print(f"certified_lines: {len(tests)} tests, {len(data['files'])} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
