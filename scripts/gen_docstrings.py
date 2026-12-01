"""gen_docstrings - the Python docstrings of the bindings, written from the comments of the headers (#384)

The `help()` of a bound class or function is the comment above its declaration in include/, never a second
text in the bindings. This script reads the headers with libclang (scripts/ci/hover_comments.py), writes
src/global/python/docstrings.h (one `docs::<Class>__<name>` constant per documented declaration that a
binding uses; the second overload of a name ends in `_2`, ...), and rewrites the documentation argument of
each `.def`, `py::class_` and `m.def` of src/global/python/bindings/*.cpp to the constant of the declaration
with the same name. A bound name without a declaration in a header keeps its text in the binding.

Syntax:
          python scripts/gen_docstrings.py [--bind] [--check] [--build DIR]

Inputs:
          --bind - first rewrite the documentation arguments of the bindings to the constants
          --check - write nothing; exit 1 if docstrings.h differs from the headers
          --build DIR - a CMake build directory with a compile_commands.json (include paths)

Outputs:
          src/global/python/docstrings.h; with --bind the rewritten bindings; the names that keep their text

See also: scripts/ci/hover_comments.py, scripts/stubs.py, tests/python/test_docstrings.py, CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import textwrap


ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "ci"))
import hover_comments  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bind", action="store_true", help="rewrite the documentation arguments of the bindings")
    parser.add_argument("--check", action="store_true", help="exit 1 if docstrings.h is out of date")
    parser.add_argument("--build", help="a CMake build directory with a compile_commands.json")
    args = parser.parse_args()
    # the comments of the headers, then the bindings that use them, then the file that carries them to C++
    table = read_table(args.build)
    kept, pending = bind_all(table, rewrite=args.bind)
    text = header_text(table)
    path = os.path.join(ROOT, DOCSTRINGS)
    if args.check:
        if pending:
            print("a binding keeps a text of its own where a header has a comment: run "
                  "python scripts/gen_docstrings.py --bind\n  " + "\n  ".join(pending), file=sys.stderr)
            sys.exit(1)
        with open(path, encoding="utf-8") as f:
            if f.read() != text:
                print(f"{DOCSTRINGS} is out of date: run python scripts/gen_docstrings.py", file=sys.stderr)
                sys.exit(1)
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"{len(table['used'])} docstrings written; {len(kept)} bound names keep their own text")
    if args.bind:
        for line in kept:
            print("  keeps its text:", line)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

DOCSTRINGS = "src/global/python/docstrings.h"
BINDINGS = "src/global/python/bindings"
SCOPES = ("CLASS_DECL", "STRUCT_DECL", "ENUM_DECL", "UNION_DECL", "CLASS_TEMPLATE")


def key_of(name, k):
    """The identifier of the k-th (0-based) declaration of a qualified name: Zonotope__plus, Zonotope__plus_2."""
    base = name.replace("::", "__")
    return base if k == 0 else f"{base}_{k + 1}"


def read_table(build=None):
    """{qualified name: [declarations with a comment, in header order]} over every header; the comment is cleaned."""
    flags = hover_comments.include_flags(build)
    index = hover_comments.make_index()
    names = {}
    for header in hover_comments.all_headers():
        for d in hover_comments.read_declarations(index, header, flags):
            if d["name"].split("::")[-1].startswith(("operator", "~")):
                continue
            d["header"] = header
            names.setdefault(d["name"], []).append(d)
    return {"names": names, "used": {}}


def normal(types):
    """Parameter types without spaces, `const`, `&` and `cora::`, to compare a binding's types with a header's."""
    return [re.sub(r"\bconst\b|&|\s|cora::", "", t) for t in types]


def declaration(table, qualified, wanted=None, count=None):
    """The (key, text) of the declaration of `qualified` that a binding means, or None: the one whose
    parameter types are `wanted`, else the first whose parameter count is `count`, else the first."""
    found = table["names"].get(qualified)
    if not found:
        return None
    pick = 0
    if wanted is not None:
        for k, d in enumerate(found):
            if normal(d["params"]) == normal(wanted):
                pick = k
                break
    elif count is not None:
        pick = next((k for k, d in enumerate(found) if len(d["params"]) == count), 0)
    comment = found[pick]["comment"]
    if not comment:
        return None
    return key_of(qualified, pick), hover_comments.clean(comment)


def bind_all(table, rewrite):
    """Walk every binding file; with `rewrite`, replace the documentation arguments that a header declaration
    covers by `docs::<key>`. Fills table['used'] with the keys in use and returns the names that keep text."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import bind_scan
    kept, pending = [], []
    for path in sorted(glob.glob(os.path.join(ROOT, BINDINGS, "bind_*.cpp"))):
        with open(path, encoding="utf-8") as f:
            source = f.read()
        # the documentation arguments that a header comment replaces
        edits = []
        for item in bind_scan.documented(source):
            if item["doc"].startswith("docs::"):
                continue
            found = declaration(table, item["qualified"], item["types"], item["count"]) if item["qualified"] else None
            if found is None:
                kept.append(f"{os.path.basename(path)}: {item['pyclass'] or 'module'}.{item['pyname'] or '(class)'}")
                continue
            key, text = found
            table["used"][key] = text
            edits.append((item["span"], f"docs::{key}"))
            pending.append(f"{os.path.basename(path)}: {item['pyclass'] or 'module'}.{item['pyname'] or '(class)'}")
        for key in set(bind_scan.used_keys(source)):
            if key not in table["used"]:
                table["used"][key] = lookup_key(table, key)
        # the rewrite goes from the end of the file, so that the offsets stay valid
        if rewrite and edits:
            for (start, end), new in sorted(edits, reverse=True):
                source = source[:start] + new + source[end:]
            with open(path, "w", encoding="utf-8") as f:
                f.write(source)
    return kept, ([] if rewrite else pending)


def lookup_key(table, key):
    """The text of a key that a binding already uses."""
    for qualified, found in table["names"].items():
        for k, d in enumerate(found):
            if key_of(qualified, k) == key and d["comment"]:
                return hover_comments.clean(d["comment"])
    raise SystemExit(f"{key}: no declaration with a comment in the headers")


def literal(text):
    """The text as adjacent C++ string literals of at most 100 columns; a paragraph break is `\\n\\n`."""
    lines = []
    for number, paragraph in enumerate(text.split("\n\n")):
        words = textwrap.wrap(paragraph, width=88, break_long_words=False, break_on_hyphens=False)
        for k, line in enumerate(words):
            last = k == len(words) - 1
            tail = "\n\n" if last and number < text.count("\n\n") else ("" if last else " ")
            lines.append("    " + json.dumps(line + tail, ensure_ascii=False))
    return "\n".join(lines)


def header_text(table):
    """The text of docstrings.h: one constant per key in use, sorted."""
    # a name line above each constant, so that the file reads like a table
    rows = []
    for key in sorted(table["used"]):
        text = table["used"][key]
        rows.append(f'// {key.replace("__", "::")}\ninline constexpr const char *{key} =\n{literal(text)};')
    body = "\n\n".join(rows)
    text = (HEADER + body + "\n\n} // namespace cora::docs\n\n"
            "// ---------------------------------------  END OF CODE  ---------------------------------------- //\n")
    # the file is written as clang-format prints it, so that the format check leaves it alone
    done = subprocess.run(["clang-format", "--assume-filename", os.path.join(ROOT, DOCSTRINGS)], input=text,
                          capture_output=True, text=True, cwd=ROOT)
    return done.stdout if done.returncode == 0 else text


# the file's docstring, and its author block with the CORA.cpp tag, as every file of the repository has them
HEADER = "\n".join([
    "// docstrings - the Python docstrings of the bindings, the comments of the headers (generated)",
    "//",
    "// Written by scripts/gen_docstrings.py from the comments above the declarations in include/: edit the",
    "// comment there and run the script, never this file. The constants are named <Class>__<name>; the second",
    "// overload of a name ends in _2, and a constructor is named as the class.",
    "//",
    "// See also: scripts/gen_docstrings.py, src/global/python/bindings/bindings.h",
    "",
    # the author block
    "// Authors:       Claude Opus 5.5",
    "// Written:       01-December-2026",
    "// Last update:   ---",
    "// Reviewed:      ---",
    "",
    "// CORA.cpp only: the Python package has no CORA counterpart.",
    "",
    "#pragma once",
    "",
    "// ----------------------------------------  BEGIN CODE  ---------------------------------------- //",
    "",
    "namespace cora::docs {",
    "",
    "",
])


if __name__ == "__main__":
    main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
