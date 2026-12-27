"""msvc_syntax - the changed C++ sources through MSVC's front end, without building anything

Most errors that only Windows finds are compile errors in a file that was just changed: a narrowing
conversion, a hidden name, a header or a template that MSVC takes differently. /Zs reads a source with the
flags of its compile command and writes no object, so neither the library nor a test program is built.

Syntax:
          python scripts/ci/msvc_syntax.py --build-dir DIR [--base REV] [-j N]

Inputs:
          --build-dir DIR - a configured Ninja build with cl (DIR/compile_commands.json)
          --base REV - the revision the change is measured from (default origin/main)
          -j N - parallel compilers (default: all CPUs)

Outputs:
          the errors of every file, each once; the exit code is 1 if there is one

See also: .github/workflows/ci.yml (job feedback-windows), scripts/check_local.py (narrowing, shadow: the same
          traps found on Linux)
"""

# Authors:       Claude Opus 5.6
# Written:       26-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# the helpers of scripts/ci sit beside this script
import affected_tests  # noqa: E402  (the changed files)
import check_quality  # noqa: E402  (the sources that a change concerns)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build-dir", required=True, help="a configured Ninja build with cl")
    parser.add_argument("--base", default="origin/main", help="the revision the change is measured from")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    # the changed sources, and one source for a changed header that none of them includes
    database = os.path.join(args.build_dir, "compile_commands.json")
    with open(database, encoding="utf-8") as handle:
        entries = {os.path.relpath(e["file"], affected_tests.ROOT).replace(os.sep, "/"): e for e in json.load(handle)}
    changed = [f for f in affected_tests.changed_since(args.base) if f.endswith(check_quality.CPP)]
    units = check_quality.tidy_units(changed, False, check_quality.translation_units(database))

    def one(unit):
        entry = entries[unit]
        done = subprocess.run(syntax_command(entry["command"]), cwd=entry["directory"], shell=True,
                              capture_output=True, text=True, errors="replace")
        return unit, done.returncode, done.stdout + done.stderr

    # every file, so that one run shows all errors
    failed, shown = [], set()
    with ThreadPoolExecutor(args.jobs) as pool:
        for unit, code, output in pool.map(one, units):
            if code:
                failed.append(unit)
                for line in problems(output) or [f"{unit}: cl ended with {code}: {output[-500:]}"]:
                    if line not in shown:
                        shown.add(line)
                        print(line)
    print(f"msvc_syntax: {len(units)} files, {len(failed)} with errors")
    return 1 if failed else 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def syntax_command(command):
    """A compile command of cl as a syntax check: /Zs for /c, no object, no debug file, no compiler cache."""
    command = re.sub(r"^\S*s?ccache(\.exe)?\s+", "", command)
    command = re.sub(r"\s[-/]F[od]\S*", "", command)
    return re.sub(r"\s[-/](c|FS|showIncludes)(?=\s)", "", command) + " /Zs"


def problems(output):
    """The lines of cl's output with an error or a warning (warnings are errors, C2220 only says so)."""
    return [line.strip() for line in output.split("\n")
            if re.search(r"(error|warning) [A-Z]+\d+:", line) and "C2220" not in line]


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
