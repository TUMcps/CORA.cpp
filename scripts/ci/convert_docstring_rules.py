"""convert_docstring_rules - the docstring changes of the rules that a script can make with certainty

Two changes are certain, so a script makes them for every library file (src/, include/): each call
under `Syntax:` goes on a line of its own (two calls on one line are split at the `;`), and the
`Operations:` section of a file docstring is removed. The script changes nothing else; a Syntax line it
cannot split with certainty (a piece is no call, or a description follows a call) stays as it is. It is
idempotent.

Syntax:
          python scripts/ci/convert_docstring_rules.py --syntax [--check]
          python scripts/ci/convert_docstring_rules.py --operations [--check]

Inputs:
          --syntax - put every call under Syntax on a line of its own
          --operations - remove the `Operations:` section of every file docstring
          --check - change nothing, list the files that would change

Outputs:
          the files changed (or, with --check, that would change), one per line

See also: scripts/ci/docstring_rules.py, scripts/ci/layout.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import re
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import docstring_rules  # noqa: E402
import layout  # noqa: E402
import syntax_forms  # noqa: E402


def main(argv):
    # the change to make, and whether to write it
    change = split_calls if "--syntax" in argv else remove_operations if "--operations" in argv else None
    if change is None:
        print(__doc__.split("\n\n")[1])
        return 2
    for path in docstring_rules.library_files():
        lines = docstring_rules.read_lines(path)
        new = change(path, lines)
        if new != lines:
            print(path)
            if "--check" not in argv:
                with open(os.path.join(docstring_rules.ROOT, path), "w", encoding="utf-8") as handle:
                    handle.write("\n".join(new))
    return 0


# Auxiliary -----------------------------------------------------------------------------------------

# a call is `x = f(...)`, `Type x = f(...)`, `f(...)` or `Type name(...)`
START = r"(?:[^=;()\s][^=;()]*[^=;()\s=!<>]\s*=(?!=)\s*\S|[\w:<>]+\s+\w+\(|[\w:.\[\]<>]+\()"
CALL = re.compile("^" + START)


def docstring_sections(path, lines):
    """(blocks, start): the sections of the docstring of the file and the file line of its first line."""
    blocks = layout.read_header(lines, "doc" if path.endswith(".py") else "//")
    if not blocks:
        return [], [], 0
    return blocks[0].texts, layout.split_blocks(blocks[0].texts), blocks[0].start


def pieces(text):
    """The calls on a line of Syntax, split at `;` outside brackets; None when the line is no list of calls
    (a piece is no call, or a piece has a column of spaces in it: a description follows the call)."""
    parts = [p.strip() for p in syntax_forms.split_top(text, ";")]
    # a call ends in `;`; text after the last `;` is a piece of its own
    flat = [p + ";" for p in parts[:-1]] + [parts[-1]] if parts[-1] else [p + ";" for p in parts[:-1]]
    if len(flat) < 2 or not all(CALL.search(p) and not re.search(r"\S\s{3,}\S", p) for p in flat):
        return None
    return flat


def split_calls(path, lines):
    """The lines of the file with one call per line under Syntax."""
    body, sections, start = docstring_sections(path, lines)
    out = list(lines)
    # from the last section up, so that the line numbers above stay
    for label, first, last in reversed(sections):
        if label != "Syntax":
            continue
        new = []
        for k in range(first + 1, last + 1):
            text, indent = body[k].strip(), len(body[k]) - len(body[k].lstrip())
            found = pieces(text) if indent <= layout.CONTENT_INDENT and docstring_rules.MANY_CALLS.search(
                text.rstrip(";")) else None
            sign = lines[start + k][:len(lines[start + k]) - len(body[k])]
            new += [sign + " " * indent + p for p in found] if found else [lines[start + k]]
        out[start + first + 1:start + last + 1] = new
    return out


def remove_operations(path, lines):
    """The lines of the file without the `Operations:` section of its docstring."""
    body, sections, start = docstring_sections(path, lines)
    out = list(lines)
    for label, first, last in reversed(sections):
        if label == "Operations":
            # the empty line above the section goes with it
            top = first - 1 if first > 0 and not body[first - 1].strip() else first
            del out[start + top:start + last + 1]
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

# ----------------------------------------  END OF CODE  ----------------------------------------- #
