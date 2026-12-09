"""shard_tests - one of n balanced shards of a build's ctest tests, by the measured test times

Syntax:
          python scripts/ci/shard_tests.py --build <dir> --shard <i>/<n> [--labels "unit oracle"] [--tests REGEX]
                                           [--names FILE] [--programs FILE] [--all-programs]
          python scripts/ci/shard_tests.py --update <ctest log>...

Method:
          a test program and its runs on the other backends (`name`, `name:eigen`) stay in one shard; the
          programs are dealt longest first to the shard with the least time so far: the seconds of its tests
          (scripts/ci/test_times.txt; an unknown test counts DEFAULT) and LINK to build it. With --all-programs
          shard 1 also builds every program that no label runs (the benchmarks): the shards compile all of it.

Outputs:
          --names - the shard's ctest names, one per line (for ctest --tests-from-file)
          --programs - the executable targets to build, one per line
          --update - scripts/ci/test_times.txt, from the result lines of ctest logs

See also: .github/workflows/build.yml (input `shard`), scripts/ci/affected_tests.py
"""

# Authors:       Claude Opus 5.5
# Written:       09-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", help="the configured build directory")
    parser.add_argument("--shard", help="i/n, 1 <= i <= n")
    parser.add_argument("--labels", default="", help="the labels to run, separated by spaces (empty: every label)")
    parser.add_argument("--tests", default="ALL", help="a regex of the ctest names to keep, or ALL")
    parser.add_argument("--names", help="write the shard's ctest names here")
    parser.add_argument("--programs", help="write the executable targets to build here")
    parser.add_argument("--all-programs", action="store_true", help="shard 1 also builds the programs no label runs")
    parser.add_argument("--update", nargs="+", metavar="LOG", help="rewrite test_times.txt from ctest logs")
    args = parser.parse_args()
    if args.update:
        return command_update(args.update)
    if not (args.build and args.shard):
        parser.error("give --build and --shard, or --update")
    index, count = (int(x) for x in args.shard.split("/"))
    if not 1 <= index <= count:
        parser.error("the shard is i/n with 1 <= i <= n")

    # 1. The tests of the labels, by program, with the time of each program
    tests = listed_tests(args.build, args.labels.split(), args.tests)
    times = read_times()
    groups = {}
    for name in tests:
        groups.setdefault(program_of(name), []).append(name)
    # 2. The executables: shard 1 also builds those that no label runs (the benchmarks)
    executables = executable_targets(args.build)
    extra = set()
    if args.all_programs:
        extra = executables - set(program_of(n) for n in listed_tests(args.build, [], "ALL"))
    # 3. Deal the programs to the shards, longest first (running and linking)
    shards = deal(groups, times, count, executables, len(extra) * LINK)
    mine = shards[index - 1]
    names = sorted(name for program in mine for name in groups[program])
    programs = {p for p in mine if p in executables} | (extra if index == 1 else set())
    if args.names:
        Path(args.names).write_text("".join(n + "\n" for n in names), encoding="utf-8")
    if args.programs:
        Path(args.programs).write_text("".join(p + "\n" for p in sorted(programs)), encoding="utf-8")
    total = sum(cost(groups[p], times) for p in mine)
    print(f"shard {index}/{count}: {len(names)} tests of {len(mine)} programs, {total / 60:.1f} test-minutes; "
          f"{len(programs)} programs to build")
    return 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

TIMES = Path(__file__).resolve().parent / "test_times.txt"

DEFAULT = 1.0  # seconds of a test that test_times.txt does not list

LINK = 2.0  # seconds to link one test program against the static library (a warm compiler cache: no compiling)

RESULT = re.compile(r"Test +#\d+: (\S+) \.+.*?(?:Passed|Failed|\*\*\*\w+)\s+([\d.]+) sec")


def program_of(name):
    """The program of a ctest name `folder/program[:backend]`."""
    return name.rsplit("/", 1)[-1].split(":", 1)[0]


def listed_tests(build, labels, tests):
    """The ctest names of the build that carry one of `labels` (any label if empty) and match `tests`."""
    out = subprocess.run(["ctest", "--test-dir", build, "--show-only=json-v1"], text=True, capture_output=True,
                         check=True).stdout
    keep = None if tests in ("ALL", "") else re.compile(tests)
    names = []
    for test in json.loads(out)["tests"]:
        found = [p["value"] for p in test.get("properties", []) if p["name"] == "LABELS"]
        if labels and not set(found[0] if found else []) & set(labels):
            continue
        if keep is None or keep.search(test["name"]):
            names.append(test["name"])
    return names


def executable_targets(build):
    """The executable targets of a Ninja build (the rules CXX_EXECUTABLE_LINKER__<target>_<config>)."""
    text = (Path(build) / "build.ninja").read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r"^build [^:]+: CXX_EXECUTABLE_LINKER__(\S+?)_[A-Za-z]+ ", text, re.M))


def read_times():
    """{ctest name: seconds} of test_times.txt (lines `<seconds> <name>`)."""
    times = {}
    if TIMES.exists():
        for line in TIMES.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                seconds, name = line.split(maxsplit=1)
                times[name.strip()] = float(seconds)
    return times


def cost(names, times):
    return sum(times.get(n, DEFAULT) for n in names)


def deal(groups, times, count, executables, first):
    """The programs split into `count` lists of about equal time (the tests, and LINK per program to
    build), longest first; the first shard starts with `first` seconds."""
    shards, loads = [[] for _ in range(count)], [first] + [0.0] * (count - 1)
    weight = {p: cost(names, times) + (LINK if p in executables else 0.0) for p, names in groups.items()}
    for program in sorted(groups, key=lambda p: (-weight[p], p)):
        k = loads.index(min(loads))
        shards[k].append(program)
        loads[k] += weight[program]
    return shards


def command_update(logs):
    """Rewrites test_times.txt from the result lines of ctest logs (the largest time of a test)."""
    times = {}
    for log in logs:
        for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
            m = RESULT.search(line)
            if m:
                times[m.group(1)] = max(times.get(m.group(1), 0.0), float(m.group(2)))
    header = "# seconds and ctest name of each test, from CI logs (python scripts/ci/shard_tests.py --update LOG...)\n"
    TIMES.write_text(header + "".join(f"{s:.1f} {n}\n" for n, s in sorted(times.items())), encoding="utf-8")
    print(f"wrote {len(times)} times to {TIMES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
