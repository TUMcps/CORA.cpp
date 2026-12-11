"""sort_header_sections - put the declarations of a class header in the fixed sections (#400), without changing the code

Rewrites the header of every set class (`include/cora/sets/<class>/<class>.h`) and dynamics class
(`include/cora/dynamics/<class>/<class>.h`) as docs/CONTRIBUTING.md says: the data members first, in a `// Data ---`
section with one member per line, then Construction, Basic, Conversions, Operators and Operations (the
dynamics classes: Simulation, Reachability, Verification, Conformance and identification), the
overrides of the base class, and the private members and friends last. Each declaration goes under the
section that the source file of its definition implies (`basic.cpp`, `operators.cpp`, ...) and the
sorted sections are in the order of the file names. Every declaration keeps its doc comment and its
text; nested types and constants stand ahead of the sections, and those that a data member names ahead
of the data. A declaration that cannot be placed (no definition in the class folder, defined in two
files) is reported and placed by its name. The script is idempotent: a header in order is not changed.

Syntax:
          python scripts/ci/sort_header_sections.py [--check] [HEADER ...]

Inputs:
          HEADER - the headers to sort (default: every tracked header of a set or dynamics class)

Outputs:
          the rewritten headers, and a line per declaration that could not be placed

Options:
          --check lists the headers that would change and writes nothing

Exit code:
          0 if every header was in order (or sorted), 1 with --check if one would change

See also: scripts/ci/header_sections.py, scripts/ci/layout.py, scripts/ci/split_class_files.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import os
import subprocess
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import header_sections  # noqa: E402


ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("headers", nargs="*")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    # the tracked headers of the covered classes, or the ones given
    names = subprocess.run(["git", "ls-files", "include"], capture_output=True, text=True, check=True, cwd=ROOT)
    headers = args.headers or [x for x in names.stdout.split("\n") if header_sections.is_target(x)]
    changed = 0
    for path in headers:
        with open(os.path.join(ROOT, path), encoding="utf-8", newline="") as handle:
            text = handle.read()
        new, notes = header_sections.sort_header(path, text)
        for note in notes:
            print(note)
        if new != text:
            changed += 1
            print(f"{path}: {'would change' if args.check else 'sorted'}")
            if not args.check:
                with open(os.path.join(ROOT, path), "w", encoding="utf-8", newline="") as handle:
                    handle.write(new)
    return 1 if args.check and changed else 0


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
