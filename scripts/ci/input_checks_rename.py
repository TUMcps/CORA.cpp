"""input_checks_rename - renames the input-check guard and marks the block of the checks (#394)

`detail::Entry entry;` becomes `detail::InputChecks checks; // ---`, `entry.check()` becomes
`checks.on()` and `entry.release()` becomes `checks.hand_over()`; then every guarded function gets
`// end of input checks ---` and an empty line after the leading checks. Idempotent: run it again
after a rebase onto a main that brought new functions (CORA_CHECK reads the local `checks`).

Syntax:
          python3 scripts/ci/input_checks_rename.py          rewrite the tracked files
          python3 scripts/ci/input_checks_rename.py --dry    only count

Outputs:
          the numbers of files and functions marked

See also: scripts/ci/layout.py, docs/CONTRIBUTING.md (Conventions)
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import re
import subprocess
import sys

import layout
from layout import CHECK_USE, CHECKISH, SETUP, units


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THIS = "scripts/ci/input_checks_rename.py"
EXTENSIONS = (".cpp", ".h", ".md", ".py", ".txt", ".sh", ".yml", ".cmake", ".in")

GUARD = re.compile(r"^(\s*)(?:const )?(?:cora::)?detail::(?:InputChecks|Validation) checks;")
END = layout.CHECKS_END
# ------------------------------------------  the text  ------------------------------------------ #

def rename(text):
    """The renames of the guard, its methods and the prose that names them."""
    kinds = {"Entry": "InputChecks", "Validation": "Validation"}
    text = GUARD_OLD_MULTI.sub(lambda m: f"{m.group(1)}{m.group(2)}{kinds[m.group(3)]} checks; // ---", text)
    for name in set(re.findall(r"\bdetail::Entry (\w+);", text)) - {"entry"}:  # a guard of another name (the tests)
        text = re.sub(rf"\b{name}\.check\(\)", f"{name}.on()", text)
        text = re.sub(rf"\b{name}\.release\(\)", f"{name}.hand_over()", text)
    text = re.sub(r"\bentry\.check\(\)", "checks.on()", text)
    text = re.sub(r"\bentry\.release\(\)", "checks.hand_over()", text)
    text = re.sub(r"\bresolve_tol\(entry\b", "resolve_tol(checks", text)
    text = text.replace("detail::Entry entry;", "detail::InputChecks checks; // ---")
    text = re.sub(r"\bdetail::Entry &entry\b", "detail::InputChecks &checks", text)
    text = re.sub(r"\bdetail::Entry\b", "detail::InputChecks", text)
    return text


GUARD_OLD_MULTI = re.compile(r"^(\s*)((?:const )?(?:cora::)?detail::)(Entry|Validation) entry;[ \t]*$", re.M)


def mark(lines):
    """Insert the closing line of the block after the leading checks of every guarded function."""
    out, changed, i = [], 0, 0
    while i < len(lines):
        out.append(lines[i])
        guard = GUARD.match(lines[i])
        i += 1
        if not guard:
            continue
        indent = len(guard.group(1))
        stop = next((k for k in range(i, len(lines))
                     if lines[k].lstrip().startswith("}") and len(lines[k]) - len(lines[k].lstrip()) < indent),
                    len(lines))
        if any(lines[k].strip() == END for k in range(i, stop)):
            continue
        end = None  # the last line of the block, None: it is empty
        parts = units(lines, i, stop, indent)
        for a, b, code in parts:
            if CHECKISH.search(code) or any(CHECKISH.search(lines[k]) for k in range(a, b + 1)
                                            if not lines[k].lstrip().startswith("//")):
                end = b
            elif not SETUP.match(code):
                break
        # a check below that run needs an intermediate result: the block ends after the last of them
        for a, b, _ in parts:
            if any(CHECK_USE.search(lines[k]) for k in range(a, b + 1) if not lines[k].lstrip().startswith("//")):
                end = max(end or b, b)
        upto = i if end is None else end + 1
        out.extend(lines[i:upto])
        out.append(" " * indent + END)
        if upto < len(lines) and lines[upto].strip() and not lines[upto].lstrip().startswith("}"):
            out.append("")
        i = upto
        changed += 1
    return out, changed


# ----------------------------------------  AUXILIARY  ------------------------------------------- #

def tracked():
    names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    files = [n for n in names.splitlines() if n.endswith(EXTENSIONS) and n != THIS]
    return [n for n in files if os.path.isfile(os.path.join(ROOT, n))]


# ===========================================  MAIN  =========================================== #

def main():
    files = functions = 0
    for name in tracked():
        path = os.path.join(ROOT, name)
        with open(path, encoding="utf-8") as f:
            old = f.read()
        text = rename(old)
        if name.endswith((".cpp", ".h")):
            lines, count = mark(text.split("\n"))
            text, functions = "\n".join(lines), functions + count
        if text != old:
            files += 1
            if "--dry" not in sys.argv:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
    print(f"{files} files, {functions} functions marked")


if __name__ == "__main__":
    main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
