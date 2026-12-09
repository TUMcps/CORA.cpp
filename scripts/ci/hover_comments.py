"""hover_comments - the comment that an editor shows for a declaration of a public header (#384)

Hovering a name in clangd (and the Python help() and stubs, which are generated from the same text)
shows the comment that clang attaches to the declaration: the block directly above it, or the
`///<` after it. This module reads the headers of include/ with libclang, the way clangd does
(`-fparse-all-comments`), and checks that every class and public declaration has such a comment, that
the comment is no author block, no CORA tag and no section divider, and that the comment stands
directly above its declaration. The text of a divider line is checked without libclang.

Syntax:
          python scripts/ci/hover_comments.py [--build DIR] [--list] [HEADER ...]

Inputs:
          HEADER - the headers to check (default: every header under include/)
          --build DIR - a CMake build directory whose compile_commands.json gives the include paths
                        (default: the first build/*/ or $CORACPP_BUILD that has one)
          --list - print each declaration with its comment, not only the problems

Outputs:
          one line per problem; read_declarations() and clean() give the text to scripts/gen_docstrings.py

Exit code:
          0 if every header is in order, 1 otherwise

See also: scripts/gen_docstrings.py, scripts/ci/layout.py, tests/global/test_layout.py, docs/CONTRIBUTING.md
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
import shlex
import subprocess
import sys


ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("headers", nargs="*", help="the headers to check (default: all under include/)")
    parser.add_argument("--build", help="a CMake build directory with a compile_commands.json")
    parser.add_argument("--list", action="store_true", help="print every declaration with its comment")
    args = parser.parse_args()
    headers = args.headers or all_headers()
    flags = include_flags(args.build)
    index = make_index()
    # one header after the other: its declarations, then the problems of those and of its dividers
    problems = 0
    for header in headers:
        header = os.path.relpath(os.path.abspath(header), ROOT)
        decls = read_declarations(index, header, flags)
        if args.list:
            for d in decls:
                print(f"{header}:{d['line']}: {d['kind']} {d['name']}: {d['comment'] or '-'}")
        for message in check_declarations(header, decls) + check_dividers(header, read_lines(header)):
            print(message)
            problems += 1
    if problems:
        print(f"{problems} problem(s): see docs/CONTRIBUTING.md (Hover and help)", file=sys.stderr)
        sys.exit(1)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

# the declarations that a hover can show a comment for (CursorKind names)
KINDS = ("CLASS_DECL", "STRUCT_DECL", "UNION_DECL", "ENUM_DECL", "ENUM_CONSTANT_DECL", "CXX_METHOD", "CONSTRUCTOR",
         "DESTRUCTOR", "CONVERSION_FUNCTION", "FUNCTION_DECL", "FUNCTION_TEMPLATE", "CLASS_TEMPLATE", "FIELD_DECL",
         "VAR_DECL", "TYPEDEF_DECL", "TYPE_ALIAS_DECL", "TYPE_ALIAS_TEMPLATE_DECL", "CONCEPT_DECL")
DEFINITIONS = ("CLASS_DECL", "STRUCT_DECL", "UNION_DECL", "ENUM_DECL")  # a forward declaration needs no comment
CONTAINERS = ("CLASS_DECL", "STRUCT_DECL", "UNION_DECL", "ENUM_DECL", "CLASS_TEMPLATE")

# what no attached comment may contain: the author block, the CORA tags, a divider
AUTHOR_BLOCK = re.compile(r"^\s*(?:/{2,3}<?|\*)?\s*(Authors|Written|Last update|Reviewed|CORA authors|CORA|"
                          r"CORA\.cpp only|PROPERTY|ORACLE):", re.MULTILINE)
DIVIDER_RUN = re.compile(r"[-=]{10,}")
DIVIDER_LINE = re.compile(r"^\s*// \S.* -{10,}\s*$")  # `    // Name -----` of a section of a class
MARKER_LINE = re.compile(r"^\s*// [-=]{10,}  .*  [-=]{10,} //\s*$")  # BEGIN CODE, AUXILIARY, END OF CODE


def all_headers():
    """Every header under include/, relative to the repository."""
    found = glob.glob(os.path.join(ROOT, "include", "**", "*.h"), recursive=True)
    return sorted(os.path.relpath(path, ROOT) for path in found if not path.endswith("cora/cora.h"))


def read_lines(path):
    """The lines of a file of the repository."""
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read().split("\n")


def include_flags(build=None):
    """The clang flags of the library headers: the include paths and the C++ standard, from the compile
    database of a build directory when there is one."""
    flags = ["-x", "c++", "-std=c++20", "-fparse-all-comments", "-Wno-pragma-once-outside-header"]
    found = None
    builds = sorted(glob.glob(os.path.join(ROOT, "build", "*")))
    candidates = [build] if build else [os.environ.get("CORACPP_BUILD")] + builds
    for directory in candidates:
        if directory and os.path.exists(os.path.join(directory, "compile_commands.json")):
            found = directory
            break
    if found:
        with open(os.path.join(found, "compile_commands.json"), encoding="utf-8") as f:
            command = shlex.split(json.load(f)[0]["command"])
        for i, word in enumerate(command):
            if word.startswith(("-I", "-D")):
                flags.append(word)
            elif word in ("-isystem", "-I") and i + 1 < len(command):
                flags += [word, command[i + 1]]
    else:
        flags += ["-I", os.path.join(ROOT, "include"), "-I", os.path.join(ROOT, "src")]
    # clang's own headers (stddef.h) are not in the libclang wheel: take the compiler's
    resource = subprocess.run(["c++", "-print-file-name=include"], capture_output=True, text=True).stdout.strip()
    if resource and os.path.isdir(resource):
        flags += ["-isystem", resource]
    return flags


def make_index():
    """A libclang index (the wheel `libclang` of scripts/requirements-quality.txt)."""
    import clang.cindex as ci
    return ci.Index.create()


def read_declarations(index, header, flags, text=None):
    """The class and public declarations of one header as dicts: kind, name (qualified by the classes),
    line, the comment clang attaches (the raw text, or None) and whether it ends on the line above the
    declaration. `text` replaces the file's contents (the tests give their own)."""
    import clang.cindex as ci
    from clang.cindex import CursorKind as K
    path = os.path.realpath(os.path.join(ROOT, header))
    source = f'#include "{path}"\n'
    # the header is parsed as the one include of a probe file, which also parses a header with #pragma once
    options = ci.TranslationUnit.PARSE_SKIP_FUNCTION_BODIES | ci.TranslationUnit.PARSE_INCOMPLETE
    unsaved = [("probe.cpp", source)]
    if text is not None:
        unsaved.append((path, text))
    tu = index.parse("probe.cpp", args=flags, unsaved_files=unsaved, options=options)
    lines = (text if text is not None else "\n".join(read_lines(header))).split("\n")
    kinds = {getattr(K, name) for name in KINDS if hasattr(K, name)}
    out = []

    # walk the declarations of this header: namespaces are entered, other files and private members skipped
    def walk(cursor, scope, ns=""):
        for child in cursor.get_children():
            if child.location.file is None or os.path.realpath(child.location.file.name) != path:
                continue
            if child.kind in (K.NAMESPACE, K.LINKAGE_SPEC):
                # the classes of the oracle (namespace lean) share their names with those of the sets
                walk(child, scope, "lean::" if child.spelling == "lean" else "")
                continue
            if child.kind not in kinds or not child.spelling:
                continue
            if child.kind.name in DEFINITIONS and not child.is_definition():
                continue
            if child.access_specifier in (ci.AccessSpecifier.PRIVATE, ci.AccessSpecifier.PROTECTED):
                continue
            # the comment clang attaches, and whether it ends right above the declaration
            comment = child.raw_comment
            first = child.extent.start.line
            qualified = (ns if child.kind.name in CONTAINERS else "") + scope + child.spelling
            out.append({"kind": child.kind.name, "name": qualified, "line": child.location.line,
                        "start": first,
                        "comment": comment, "adjacent": adjacent(comment, lines, first, child.location.line),
                        "params": parameter_types(child)})
            if child.kind.name in CONTAINERS:
                walk(child, (ns if not scope else "") + scope + child.spelling + "::")

    walk(tu.cursor, "")
    return out


def parameter_types(cursor):
    """The parameter types of a function, as clang spells them (the key that tells overloads apart)."""
    return [arg.type.spelling for arg in cursor.get_arguments()] if cursor.kind.name != "FIELD_DECL" else []


def adjacent(comment, lines, first, line):
    """Whether the attached comment ends right above the declaration (its first line), or is a `///<` on
    its line: no empty line stands between a comment and what it describes."""
    if not comment:
        return True
    if comment.lstrip().startswith(("///<", "/**<", "//!<")):
        return True
    last = comment.rstrip().split("\n")[-1].strip()
    above = lines[first - 2].strip() if first >= 2 else ""
    return above == last or lines[line - 2].strip() == last


def check_declarations(header, decls):
    """The problems of one header: a declaration without a comment, a comment that is an author block, a
    CORA tag or a divider, a comment that is separated from its declaration by an empty line."""
    issues = []
    for d in decls:
        where = f"{header}:{d['line']}: {d['kind'].lower().replace('_decl', '')} {d['name']}"
        if not d["comment"]:
            issues.append(f"{where}: no comment directly above it (one short sentence of what it is or does)")
            continue
        if AUTHOR_BLOCK.search(d["comment"]):
            issues.append(f"{where}: the attached comment is an author block or a CORA tag: put its own comment "
                          "between them and the declaration")
        if DIVIDER_RUN.search(d["comment"]):
            issues.append(f"{where}: the attached comment holds a divider line: give the declaration its own "
                          "comment, with the divider and an empty line above it")
        if not d["adjacent"]:
            issues.append(f"{where}: an empty line stands between the comment and the declaration: remove it")
    return issues


def check_dividers(header, lines):
    """Each section divider of a header (`    // Name ----...`) has an empty line below it, so that it never
    becomes the comment of the first declaration under it."""
    issues = []
    for i, line in enumerate(lines[:-1]):
        if DIVIDER_LINE.match(line) and not MARKER_LINE.match(line) and lines[i + 1].strip():
            issues.append(f"{header}:{i + 1}: the divider has no empty line below it: add one")
    return issues


def clean(comment):
    """The text of a raw comment as a docstring: the comment signs removed, the lines of a paragraph joined
    by a space, the paragraphs separated by an empty line."""
    rows = []
    for row in comment.strip().split("\n"):
        row = re.sub(r"^\s*(///<|//!<|///|//!|//|/\*\*<|/\*\*|\*/|\*)\s?", "", row)
        if not row.startswith("NOLINT"):  # a clang-tidy waiver between the comment and the declaration
            rows.append(row.rstrip())
    paragraphs, current = [], []
    for row in rows:
        if row.strip():
            current.append(row.strip())
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs)



if __name__ == "__main__":
    main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
