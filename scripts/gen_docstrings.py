"""gen_docstrings - the Python docstrings of the bindings, written from the comments of the headers (#384)

The `help()` of a bound class or function is the comment above its declaration in include/, never a second
text in the bindings. This script reads the headers with libclang (scripts/ci/hover_comments.py) and writes
src/global/docstrings.cpp, compiled once into the library: one `docs::<Class>_<name>` constant per documented
declaration that a binding uses (the second overload of a name ends in `_2`, ...; src/global/python/docstrings.h
declares them for the bindings), and the index of cora::help (src/global/doc_index.h): every documented class,
constructor, method, property, operator and free function with its comment, its module, the bases of a class,
and the documentation block of the source file of a function as written. It rewrites the documentation
argument of each `.def`, `py::class_` and `m.def` of src/global/python/bindings/*.cpp to the constant of the
declaration with the same name. A bound name without a declaration in a header keeps its text in the binding.

Syntax:
          python scripts/gen_docstrings.py [--bind] [--check] [--build DIR]

Inputs:
          --bind - first rewrite the documentation arguments of the bindings to the constants
          --check - write nothing; exit 1 if docstrings.h differs from the headers
          --build DIR - a CMake build directory with a compile_commands.json (include paths)

Outputs:
          src/global/docstrings.cpp and src/global/python/docstrings.h; with --bind the rewritten bindings; the
            names that keep their text

See also: scripts/ci/hover_comments.py, scripts/stubs.py, tests/python/test_docstrings.py, docs/CONTRIBUTING.md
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
    files = {DOCSTRINGS: header_text(table), DOC_SOURCE: source_text(table)}
    # --check: nothing pending, and the files as they would be written
    if args.check:
        if pending:
            print("a binding keeps a text of its own where a header has a comment: run "
                  "python scripts/gen_docstrings.py --bind\n  " + "\n  ".join(pending), file=sys.stderr)
            sys.exit(1)
        for name, text in files.items():
            with open(os.path.join(ROOT, name), encoding="utf-8") as f:
                if f.read() != text:
                    print(f"{name} is out of date: run python scripts/gen_docstrings.py", file=sys.stderr)
                    sys.exit(1)
        return
    # else the files are written
    for name, text in files.items():
        with open(os.path.join(ROOT, name), "w", encoding="utf-8") as f:
            f.write(text)
    print(f"{len(table['used'])} docstrings written; {len(kept)} bound names keep their own text")
    if args.bind:
        for line in kept:
            print("  keeps its text:", line)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

DOCSTRINGS = "src/global/python/docstrings.h"
DOC_SOURCE = "src/global/docstrings.cpp"
BINDINGS = "src/global/python/bindings"
SCOPES = ("CLASS_DECL", "STRUCT_DECL", "ENUM_DECL", "UNION_DECL", "CLASS_TEMPLATE")


def key_of(name, k):
    """The identifier of the k-th (0-based) declaration of a qualified name: Zonotope_plus, Zonotope_plus_2."""
    base = name.replace("::", "_")
    return base if k == 0 else f"{base}_{k + 1}"


def read_table(build=None):
    """{qualified name: [declarations with a comment, in header order]} over every header; the comment is cleaned."""
    flags = hover_comments.include_flags(build)
    index = hover_comments.make_index()
    names = {}
    for header in hover_comments.all_headers():
        for d in hover_comments.read_declarations(index, header, flags):
            if d["name"].split("::")[-1].startswith("~"):
                continue
            d["header"] = header
            names.setdefault(d["name"], []).append(d)
    return {"names": names, "used": {}, "bound": set()}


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
            if item["qualified"] and not (item["pyname"] or "").startswith("_"):
                table["bound"].add(item["qualified"].replace("lean::", "lean."))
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
    """The text as adjacent C++ string literals of at most 100 columns; a paragraph break is `\\n\\n`; a text
    with single line breaks (a file block) keeps them, one literal per line."""
    if re.search(r"[^\n]\n[^\n]", text):
        rows = text.split("\n")
        return "\n".join("    " + json.dumps(row + ("\n" if k < len(rows) - 1 else ""), ensure_ascii=False)
                         for k, row in enumerate(rows))
    lines = []
    for number, paragraph in enumerate(text.split("\n\n")):
        words = textwrap.wrap(paragraph, width=88, break_long_words=False, break_on_hyphens=False)
        for k, line in enumerate(words):
            last = k == len(words) - 1
            tail = "\n\n" if last and number < text.count("\n\n") else ("" if last else " ")
            lines.append("    " + json.dumps(line + tail, ensure_ascii=False))
    return "\n".join(lines)


def clang_format(text, path):
    """The text as clang-format prints it for `path`, so that the format check leaves the file alone."""
    done = subprocess.run(["clang-format", "--assume-filename", os.path.join(ROOT, path)], input=text,
                          capture_output=True, text=True, cwd=ROOT)
    return done.stdout if done.returncode == 0 else text


def header_text(table):
    """The text of docstrings.h: the declaration of each constant in use, sorted."""
    rows = [f"extern const char *const {key};" for key in sorted(table["used"])]
    text = (HEADER + "\n".join(rows) + "\n\n} // namespace cora::docs\n\n" + END)
    return clang_format(text, DOCSTRINGS)


def source_text(table):
    """The text of docstrings.cpp: the constants of the bindings, then the records of the help."""
    # a name line above each constant and record, so that the file reads like a table
    rows = []
    for key in sorted(table["used"]):
        rows.append(f'// {key}\nconst char *const {key} =\n{literal(with_help(key, table["used"][key]))};')
    records = []
    for r in doc_records(table):
        fields = ",".join("\n" + (literal(r[k]) if r[k] else '    ""') for k in RECORD_FIELDS)
        fields += ",\n    " + ("true" if r["qualified"] in table["bound"] else "false")
        records.append(f"    // {r['name']} ({r['kind']})\n    {{{fields}}},")
    text = (SOURCE_HEADER + "\n\n".join(rows) + "\n\n} // namespace cora::docs\n\nnamespace cora::detail {\n\n"
            "// the records, sorted by name\nconst DocRecord doc_records[] = {\n" + "\n".join(records) +
            "\n};\n\n// the number of records\nconst std::size_t doc_record_count = " + str(len(records)) +
            ";\n\n} // namespace cora::detail\n\n" + END)
    return clang_format(text, DOC_SOURCE)


def with_help(key, text):
    """The docstring of an operation that takes alg ends with the call of help that lists them."""
    found = re.fullmatch(r"(\w+?)_(\w+?)(?:_\d+)?", key)
    if not found or (found.group(1), found.group(2)) not in alg_operations():
        return text
    return f'{text}\n\nThe algorithms (alg) and their options: cora.help({found.group(1)}.{found.group(2)}, "alg").'


def alg_operations():
    """{(class, operation)} of the operations that take alg, from the list of register_algorithm.h."""
    with open(os.path.join(ROOT, "include/cora/cont_dynamics/algorithms/register_algorithm.h"), encoding="utf-8") as f:
        return set(re.findall(r"Operation<(\w+),\s*\w+,\s*(\w+),", f.read()))


# The fields of a record, in the order of DocRecord (src/global/doc_index.h).
RECORD_FIELDS = ("name", "parent", "kind", "module", "group", "bases", "comment", "block", "signature")

# The module of a folder of include/cora, the first that matches; the rest of global/ is cora itself.
MODULES = (("cont_set/", "sets"), ("matrix_set/", "sets"), ("cont_dynamics/", "dynamics"),
           ("hybrid_dynamics/", "dynamics"), ("nn/rl/", "nn.rl"), ("nn/", "nn"), ("specification/", "specification"),
           ("global/plot/", "plotting"), ("global/expr/", "tensor"), ("global/oracle/", "lean"), ("", "cora"))

# The groups of the classes of dynamics in the overview, by folder; the rest are results and problems.
DYNAMICS_GROUPS = (("cont_dynamics/algorithms", "algorithms"), ("cont_dynamics/linear_sys_dt", "discrete time"),
                   ("cont_dynamics/nonlinear_sys_dt", "discrete time"), ("cont_dynamics/linear_arx", "discrete time"),
                   ("cont_dynamics/nonlinear_arx", "discrete time"), ("hybrid_dynamics", "hybrid"),
                   ("cont_dynamics/neur_net_contr_sys", "controlled"), ("cont_dynamics/linear_sys/", "continuous"),
                   ("cont_dynamics/nonlinear_sys/", "continuous"), ("cont_dynamics/lin_param_sys", "continuous"),
                   ("cont_dynamics/nonlin_das_sys", "continuous"))

KIND_OF = {"CLASS_DECL": "class", "STRUCT_DECL": "class", "CLASS_TEMPLATE": "class", "ENUM_DECL": "class",
           "CONSTRUCTOR": "constructor", "CXX_METHOD": "method", "FUNCTION_TEMPLATE": "method",
           "FIELD_DECL": "property", "FUNCTION_DECL": "function"}


def doc_records(table):
    """The records of the help, sorted by name and then in header order (see the file's description)."""
    records = []
    primary = {}
    for qualified, found in table["names"].items():
        for d in found:
            top = "::" not in qualified.replace("lean::", "")
            if d["kind"] in ("CLASS_DECL", "STRUCT_DECL", "CLASS_TEMPLATE") and top:
                primary.setdefault(d["header"], qualified)
    for qualified, found in table["names"].items():
        for d in found:
            record = record_of(qualified, d, primary)
            if record:
                records.append(record)
    records = sorted(records, key=lambda r: (r["name"], r["kind"]))
    # the block of a file once per name: the overloads share their file
    shown = set()
    for record in records:
        if (record["name"], record["block"]) in shown:
            record["block"] = ""
        else:
            shown.add((record["name"], record["block"]))
    return records


def record_of(qualified, d, primary):
    """The record of one declaration, None for a kind the help does not show."""
    kind = KIND_OF.get(d["kind"])
    if kind is None or not d["comment"]:
        return None
    parts = qualified.replace("lean::", "lean.").split("::")
    member, parent = parts[-1], ".".join(parts[:-1])
    if kind in ("method", "function"):
        if not parent and member.startswith("operator"):
            parent = primary.get(d["header"], "").replace("lean::", "lean.")
        kind = ("operator" if member.startswith("operator") else "method") if parent else "function"
    if kind == "class":
        parent, member = "", ".".join(parts)
    rel = d["header"].split("include/cora/", 1)[-1]
    module = next(m for prefix, m in MODULES if rel.startswith(prefix))
    if module == "dynamics" and rel.startswith("cont_dynamics/algorithms/"):
        module = "dynamics.alg"
    group = next((g for prefix, g in DYNAMICS_GROUPS if rel.startswith(prefix)), "")
    if module == "cora":
        group = os.path.splitext(os.path.basename(rel))[0]  # the header, for the settings of the overview
    name = member if kind == "class" else (f"{parent}.{member}" if parent else member)
    return {"qualified": qualified.replace("lean::", "lean."), "name": name, "parent": parent, "kind": kind,
            "module": module, "group": group,
            "bases": bases_of(d, member) if kind == "class" else "",
            "comment": hover_comments.clean(d["comment"]),
            "block": file_block(rel, parent, member, kind) if kind in ("method", "function", "constructor", "class")
            else "", "signature": "(" + ", ".join(simple_type(t) for t in d["params"]) + ")"
            if kind in ("method", "function", "constructor", "operator") else ""}


def simple_type(text):
    """A parameter type as the help shows it: without const, cora:: and the namespaces of the library."""
    text = re.sub(r"\bconst\s+|\bcora::(\w+::)*", "", text)
    return re.sub(r"\s*&$", "", text).strip()


def bases_of(d, name):
    """The base classes of a class, from its header: "ContSet", or several separated by commas."""
    text = "\n".join(hover_comments.read_lines(d["header"]))
    found = re.search(rf"\b(?:class|struct)\s+{re.escape(name.split('.')[-1])}\b(?:\s+final)?\s*:\s*([^{{]+)\{{", text)
    if not found:
        return ""
    names = [re.sub(r"^(public|protected|private|virtual)\s+", "", b.strip()) for b in found.group(1).split(",")]
    return ",".join(re.sub(r"^(\w+::)*", "", b).split("<")[0] for b in names if b)


def file_block(rel, parent, member, kind):
    """The documentation block of the source file of a function as written: its first comment block,
    the comment signs removed; "" if it has no file of its own (basic.cpp, a template)."""
    folder = os.path.dirname(rel)
    stem = member if kind != "constructor" else os.path.splitext(os.path.basename(rel))[0]
    if kind == "class":
        stem = os.path.splitext(os.path.basename(rel))[0]
    for candidate in (os.path.join("src", folder, stem + ".cpp"),):
        path = os.path.join(ROOT, candidate)
        if os.path.exists(path) and os.path.basename(path) not in ("basic.cpp", "operators.cpp", "conversions.cpp"):
            lines = []
            for line in hover_comments.read_lines(candidate):
                if not line.startswith("//"):
                    break
                lines.append(re.sub(r"^// ?", "", line))
            return "\n".join(lines).rstrip()
    return ""


# the file's docstring, and its author block with the CORA.cpp tag, as every file of the repository has them
HEADER = "\n".join([
    "// docstrings - the docstrings of the bindings, declared (src/global/docstrings.cpp)",
    "//",
    "// Written by scripts/gen_docstrings.py from the comments above the declarations in include/: edit the",
    "// comment there and run the script, never this file. The constants are named <Class>_<name>; the second",
    "// overload of a name ends in _2, and a constructor is named as the class.",
    "//",
    "// See also: scripts/gen_docstrings.py, src/global/docstrings.cpp, bindings/bindings.h",
    "",
    # the author block
    "// Authors:       Claude Opus 5.5",
    "// Written:       01-December-2026",
    "// Last update:   09-December-2026",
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

# the docstring of the source, its author block, and its includes
SOURCE_HEADER = "\n".join([
    "// docstrings - the comments of the headers and the blocks of the source files, for help (generated)",
    "//",
    "// Written by scripts/gen_docstrings.py: edit the comment in the header or the block of the source file and",
    "// run the script, never this file. First the constants of the Python bindings (docs::<Class>_<name>), then",
    "// the records of cora::help: every documented class, constructor, method, property, operator and function,",
    "// sorted by name, with its module, the bases of a class, and the documentation block of its file.",
    "//",
    "// See also: scripts/gen_docstrings.py, src/global/doc_index.h, src/global/python/docstrings.h",
    "",
    # the author block
    "// Authors:       Claude Opus 5.5",
    "// Written:       09-December-2026",
    "// Last update:   ---",
    "// Reviewed:      ---",
    "",
    "// CORA.cpp only: MATLAB's help reads the comments of the files.",
    "",
    "// ----------------------------------------  BEGIN CODE  ---------------------------------------- //",
    "",
    # the includes and the namespace of the constants
    '#include "global/doc_index.h"',
    '#include "global/python/docstrings.h"',
    "",
    "#include <cstddef>",
    "",
    "namespace cora::docs {",
    "",
    "",
])

END = "// ---------------------------------------  END OF CODE  ---------------------------------------- //\n"


if __name__ == "__main__":
    main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
