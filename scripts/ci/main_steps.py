"""main_steps - the main functions over the statement limit, and the step numbers of the rest (#404)

A main function (the operation under MAIN in src/<group>/<class>/<op>.cpp) has at most
layout.MAIN_MAX_STATEMENTS statements, its input-check block left out; its steps stand in aux_
helpers, each with a comment above it. This script lists the offenders by size, rewrites the
three owed lists that layout.py reads, and renumbers the `// 1.`, `// 2.a` step comments of a function
whose numbers got out of order.

Syntax:
          python3 scripts/ci/main_steps.py [--top N]
          python3 scripts/ci/main_steps.py --write-owed
          python3 scripts/ci/main_steps.py --fix PATH ...

Inputs:
          N - how many offenders to list (default 40)
          PATH - the files whose step comments are renumbered

Outputs:
          the offenders by size, the owed lists (they only shrink), the renumbered files

See also: scripts/ci/layout.py, CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   02-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import glob
import os
import sys

import layout


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read().split("\n")


def offenders():
    """[(statements, path, name)] of the main functions over the limit, no waiver among them."""
    found = []
    for full in sorted(glob.glob(os.path.join(ROOT, "src/**/*.cpp"), recursive=True)):
        path = os.path.relpath(full, ROOT)
        if not layout.is_steps_file(path):
            continue
        lines = read(path)
        skip = layout.waived(lines, "length")
        sizes = {}
        for name, first, sig, body in layout.main_functions(lines):
            if any(i in skip for i in range(first - 1, sig + 1)):
                continue
            sizes[name] = max(sizes.get(name, 0), layout.step_count(lines, body))
        found += [(n, path, name) for name, n in sizes.items() if n > layout.MAIN_MAX_STATEMENTS]
    return sorted(found, key=lambda x: (-x[0], x[1], x[2]))


def uncommented():
    """[(steps, path, name)] of the main functions with steps without a comment, overloads together."""
    found = []
    for full in sorted(glob.glob(os.path.join(ROOT, "src/**/*.cpp"), recursive=True)):
        path = os.path.relpath(full, ROOT)
        if not layout.is_steps_file(path):
            continue
        lines, missing = read(path), {}
        for name, _, _, body in layout.main_functions(lines):
            missing[name] = missing.get(name, 0) + len(layout.uncommented_steps(lines, body))
        found += [(n, path, name) for name, n in missing.items() if n]
    return found


def write_comments_owed():
    """Rewrites main_comments_owed.txt; 1 when a function lacks comments and is not owed."""
    # the first writing makes the list; later ones only shrink it
    first, old = not os.path.exists(layout.COMMENTS_OWED), layout.owed_step_comments()
    found = uncommented()
    for _, path, name in found:
        if not first and (path, name) not in old:
            print(f"{path}::{name} has steps without a comment and is not owed: comment them")
            return 1
    with open(layout.COMMENTS_OWED, "w", encoding="utf-8") as f:
        f.write("# The main functions with steps without a comment above them: path::name count.\n# The list may "
                "only shrink: a function leaves it once every step has a comment; none is added. Reason for all: "
                "not commented yet (#404).\n")
        for n, path, name in found:
            f.write(f"{path}::{name} {min(n, old.get((path, name), n))}\n")
    print(len(found), "owe step comments")
    return 0


def write_late_owed():
    """Rewrites late_checks_owed.txt; 1 when a file has late input checks and is not owed."""
    first, old, found = not os.path.exists(layout.LATE_OWED), layout.owed_late_checks(), []
    for full in sorted(glob.glob(os.path.join(ROOT, "src/**/*.cpp"), recursive=True)) + sorted(
            glob.glob(os.path.join(ROOT, "include/**/*.h"), recursive=True)):
        path = os.path.relpath(full, ROOT)
        if path.startswith(layout.STEPS_EXEMPT):
            continue
        n = len(layout.late_checks(read(path)))
        if n and not first and path not in old:
            print(f"{path} has late input checks and is not owed: move them under the guard")
            return 1
        if n:
            found.append((path, min(n, old.get(path, n))))
    with open(layout.LATE_OWED, "w", encoding="utf-8") as f:
        f.write("# The files with input checks after the first call under the guard: path count.\n# The list may "
                "only shrink: a file leaves it once all its checks are in the one call; none is added. Reason for "
                "all: not moved yet (#394).\n")
        f.writelines(f"{path} {n}\n" for path, n in found)
    print(len(found), "owe late checks")
    return 0


def renumber(lines):
    """The lines with the step comments of every function numbered 1, 2, ... and 2.a, 2.b, ...: a
    comment keeps its letter when the line before it was a letter of the same step in the source."""
    out = list(lines)
    # per function: the steps get the numbers 1, 2, ... and the letters a, b, ...
    for _, _, _, body in layout.main_functions(lines):
        number, letter, previous = 0, None, None
        for i in body:
            m = layout.STEP.match(lines[i])
            if not m or len(m.group(1)) != 4:
                continue
            # a plain step starts a number, a lettered one continues or starts its step
            if m.group(3) is None:
                number, letter = number + 1, None
                text = f"{number}."
            else:
                # a lettered comment continues its step when it follows one of the same number
                if previous is not None and previous[0] == m.group(2) and letter is not None:
                    letter = chr(ord(letter) + 1)
                else:
                    number, letter = number + 1, "a"
                text = f"{number}.{letter}"
            # the comment text with the new number
            previous = (m.group(2), m.group(3))
            out[i] = lines[i][:m.start(2)] + text + lines[i][m.end() - 1:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--write-owed", action="store_true")
    ap.add_argument("--fix", nargs="*")
    args = ap.parse_args()
    # --fix: renumber the steps of the files
    if args.fix is not None:
        for path in args.fix:
            lines = read(path)
            fixed = renumber(lines)
            if fixed != lines:
                with open(os.path.join(ROOT, path), "w", encoding="utf-8") as f:
                    f.write("\n".join(fixed))
                print("renumbered", path)
        return 0
    # the offenders, listed or written as the owed list
    found = offenders()
    if args.write_owed:
        old = layout.owed_main_functions()
        for _, path, name in found:
            if (path, name) not in old:
                print(f"{path}::{name} is over the limit and not owed: refactor it")
                return 1
        with open(layout.STEPS_OWED, "w", encoding="utf-8") as f:
            f.write("# The main functions over the statement limit (layout.MAIN_MAX_STATEMENTS), largest first: "
                    "path::name count.\n# The list may only shrink: a function leaves it once it is within "
                    "the limit; none is added. Reason for all: not refactored yet (#404).\n")
            for n, path, name in found:
                f.write(f"{path}::{name} {min(n, old.get((path, name), n))}\n")
        print(len(found), "owed")
        return write_comments_owed() or write_late_owed()
    # the list of the largest
    print(len(found), "main functions over", layout.MAIN_MAX_STATEMENTS, "statements")
    for n, path, name in found[:args.top]:
        print(f"{n:4d}  {path}::{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
