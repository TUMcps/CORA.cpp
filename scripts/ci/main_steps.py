"""main_steps - the main functions over the statement limit, and the step numbers of the rest (#404)

A main function (the operation under MAIN in src/<group>/<class>/<op>.cpp) has at most
layout.MAIN_MAX_STATEMENTS statements, its input-check block left out; its steps stand in aux_
helpers, each with a comment above it. This script lists the offenders by size and renumbers the
`// 1.`, `// 2.a` step comments of a function whose numbers got out of order: the steps in a loop or
branch body carry the number of the enclosing step and the letters a, b, ... (a body with one idea
takes none), and a step comment that repeats the one above it for statements the first already
covers (at most layout.MAX_GROUP) is dropped.

Syntax:
          python3 scripts/ci/main_steps.py [--top N]
          python3 scripts/ci/main_steps.py --fix PATH ...
          python3 scripts/ci/main_steps.py --init | --shrink

Inputs:
          N - how many offenders to list (default 40)
          PATH - the files whose step comments are renumbered
          --init - write scripts/ci/steps_unconverted.txt: the files that break a step rule
          --shrink - remove the files that follow the rules (or no longer exist) from that list

Outputs:
          the offenders by size, the renumbered files, the number of files left on the list

See also: scripts/ci/layout.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   07-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import glob
import os
import sys

import layout


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def step_files():
    """The files the step rules cover, sorted."""
    found = glob.glob(os.path.join(ROOT, "src/**/*.cpp"), recursive=True)
    return sorted(p for p in (os.path.relpath(f, ROOT) for f in found) if layout.is_steps_file(p))


def write_list(paths):
    with open(layout.STEPS_LIST, "w", encoding="utf-8") as f:
        f.write("".join(p + "\n" for p in sorted(paths)))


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


def merge_repeats(lines):
    """The lines without the step comments that repeat the comment above them: a numbered comment with the
    text of the one before it, above a statement that group of at most MAX_GROUP statements can cover."""
    drop = set()
    for _, _, _, body in layout.main_functions(lines):
        current = None  # [text, compound, statements]
        for start, code in layout.top_steps(lines, body):
            m = layout.STEP.match(lines[start])
            compound = bool(layout.COMPOUND.match(code))
            joins = current and not compound and not current[1] and current[2] < layout.MAX_GROUP \
                and lines[start - 1].strip()
            # a comment that says the same as the one above it adds nothing: its statement joins that step
            if m and joins and lines[start][m.end():].strip() == current[0]:
                drop.add(start)
                current[2] += 1
            elif m:
                current = [lines[start][m.end():].strip(), compound, 1]
            elif joins:
                current[2] += 1
            else:
                current = None
    return [line for i, line in enumerate(lines) if i not in drop]


def renumber(lines):
    """The lines with the step comments of every function numbered 1, 2, ... and 2.a, 2.b, ...: a
    comment keeps its letter when the line before it was a letter of the same step in the source. The
    comments in a body take the letters a, b, ... of their step; repeats are dropped first."""
    lines = merge_repeats(lines)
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
    # per body of a loop or branch: the number of the enclosing step and the letters a, b, ...
    for _, _, _, body in layout.main_functions(out):
        for i, want in layout.nested_steps(out, body):
            m = layout.STEP.match(out[i])
            if want is None:
                out[i] = out[i][:m.start(2)] + out[i][m.end():]
            else:
                out[i] = out[i][:m.start(2)] + want + out[i][m.end() - 1:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--fix", nargs="*")
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--shrink", action="store_true")
    args = ap.parse_args()
    # --init: every file that breaks a rule; --shrink: the listed files that still break one
    if args.init or args.shrink:
        pool = step_files() if args.init else sorted(p for p in layout.steps_unconverted()
                                                     if os.path.isfile(os.path.join(ROOT, p)))
        write_list([p for p in pool if layout.main_step_issues(read(p))])
        print(len(layout.steps_unconverted()), "files not converted yet")
        return 0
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
    # the offenders by size
    found = offenders()
    # the list of the largest
    print(len(found), "main functions over", layout.MAIN_MAX_STATEMENTS, "statements")
    for n, path, name in found[:args.top]:
        print(f"{n:4d}  {path}::{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
