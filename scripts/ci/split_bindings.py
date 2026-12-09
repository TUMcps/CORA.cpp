"""split_bindings - one Python binding file per class or module, without changing a binding (#379)

Splits `src/global/python/bindings.cpp` into `src/global/python/bindings/bind_<x>.cpp`, one per
`bind_<x>(m)` that the module calls. A helper that one binding uses moves into its file (an
anonymous namespace under AUXILIARY); a helper that several use becomes an inline function of
`bindings/bindings.h`, which also holds the includes, the using-declarations and the declaration of
every `bind_<x>`. bindings.cpp keeps PYBIND11_MODULE and the calls. The code of every binding and
helper stays as it is (a shared helper gains `inline`).

Syntax:
          python scripts/ci/split_bindings.py [--dry-run]

Inputs:
          none; it reads src/global/python/bindings.cpp

Outputs:
          bindings/bindings.h, bindings/bind_<x>.cpp for every binding, and the shortened bindings.cpp

See also: docs/CONTRIBUTING.md, scripts/ci/split_class_files.py
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import os
import re
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layout  # noqa: E402


ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FOLDER = "src/global/python"
NOLINT_BEGIN = "// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat"
NOLINT_END = "// NOLINTEND(backend,clones)"
SECTION_LINE = re.compile(r"^// .* -{10,}$")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    lines = open(os.path.join(ROOT, FOLDER, "bindings.cpp"), encoding="utf-8").read().split("\n")
    at = layout.marker_lines(lines, "cpp")
    if not at["AUXILIARY"]:
        return 0  # bindings.cpp holds the module only: split already
    begin, aux, main_at, end = at["BEGIN"][0], at["AUXILIARY"][0], at["MAIN"][0], at["END"][0]
    blocks = layout.read_header(lines, "//")
    # the docstring and the blocks below it stay with bindings.cpp; the new files get the author block
    author = next(b.texts for b in blocks[1:] if b.texts[0].startswith("Authors:"))
    top = lines[:begin]
    prelude = [x for x in lines[begin + 1:aux] if x.strip() and not x.startswith("// NOLINTBEGIN")]
    # the definitions of the file and the module function with its calls
    chunks = read_chunks(lines[aux + 1:main_at])
    module = [x for x in lines[main_at + 1:end] if x != NOLINT_END]
    # the Rng binding sits in the module function: it becomes a binder of its own
    rng = take_rng(module)
    if rng:
        chunks.append(Chunk(["void bind_rng(py::module_ &m) {"] + rng + ["}"], "bind_rng"))
    calls = [m.group(1) for x in module for m in [re.match(r"\s+(bind_\w+)\(m\);", x)] if m]
    # a binding is a chunk that the module calls; the other chunks are helpers
    units = {c.name: c for c in chunks if c.name in calls}
    helpers = [c for c in chunks if c.name not in calls]
    # the helpers by name (overloads share one)
    by_name = {}
    for c in helpers:
        by_name.setdefault(c.name, []).append(c)
    # per binding: the helpers it needs, directly or through other helpers
    needs = {name: closure(unit, by_name) for name, unit in units.items()}
    # which bindings use each helper: one means it moves into that file, several make it shared
    users = {}
    for name, chunk_list in needs.items():
        for c in chunk_list:
            users.setdefault(id(c), set()).add(name)
    shared = [c for c in helpers if len(users.get(id(c), ())) > 1]
    stray = [c.name for c in helpers if id(c) not in users]
    if stray:
        print(f"helpers that no binding uses (kept in bindings.h): {stray}")
        shared += [c for c in helpers if id(c) in {id(x) for x in helpers if id(x) not in users}]
    # the files: the shared header, one source per binding, the shortened bindings.cpp
    files = {}
    files[f"{FOLDER}/bindings/bindings.h"] = header(top, author, prelude, shared, calls)
    for name in calls:
        own = [c for c in needs[name] if id(c) not in {id(x) for x in shared}]
        files[f"{FOLDER}/bindings/{name}.cpp"] = source(top, author, name, own, units[name])
    files[f"{FOLDER}/bindings.cpp"] = remaining(top, lines, begin, module, calls, rng)
    for path, text in files.items():
        print(path, len(text.split("\n")), "lines")
        if not args.dry_run:
            os.makedirs(os.path.dirname(os.path.join(ROOT, path)), exist_ok=True)
            with open(os.path.join(ROOT, path), "w", encoding="utf-8", newline="") as handle:
                handle.write(text)
    return 0


class Chunk:
    """A top-level definition of the file, with the comment lines above it."""

    def __init__(self, lines, name):
        self.lines, self.name = lines, name
        self.code = "\n".join(code for code, _ in layout.scan(lines, "cpp"))

    def uses(self, other_name):
        return re.search(rf"\b{re.escape(other_name)}\b", self.code) is not None


def read_chunks(lines):
    """The chunks between AUXILIARY and MAIN: blank lines at depth zero separate them; section lines go."""
    code = [c for c, _ in layout.scan(lines, "cpp")]
    chunks, current, depth, preproc = [], [], 0, 0
    for i, line in enumerate(lines):
        text = code[i]
        if depth == 0 and preproc == 0:
            # section lines, namespace braces and empty lines between chunks belong to nobody
            skipped = not current and (SECTION_LINE.match(line) or line in ("namespace {", "} // namespace"))
            if not line.strip() or skipped:
                continue
        current.append(line)
        if line.startswith("#if"):
            preproc += 1
        elif line.startswith("#endif"):
            preproc -= 1
        elif not line.startswith("#"):
            depth += text.count("{") - text.count("}") + text.count("(") - text.count(")")
        # a definition ends where its braces close
        if depth == 0 and preproc == 0 and (text.rstrip().endswith(("}", ";")) or line.startswith("#endif")) \
                and any(not x.startswith("//") for x in current):
            chunks.append(Chunk(current, name_of(current)))
            current = []
    return chunks


def name_of(lines):
    """The name that a chunk defines: the function, class or variable."""
    code = " ".join(c for c, _ in layout.scan([x for x in lines if not x.startswith("#")], "cpp"))
    code = strip_template(code.strip())
    m = re.match(r"(?:class|struct)\s+(\w+)", code) or re.match(r"using\s+(\w+)\s*=", code)
    if m:
        return m.group(1)
    head = code.split("{")[0]
    m = re.search(r"(\w+)\s*\(", head)
    if m:
        return m.group(1)
    m = re.search(r"(\w+)\s*(?:=|;)", head)
    return m.group(1) if m else "?"


def strip_template(code):
    """The text without a leading `template <...>`."""
    if not code.startswith("template"):
        return code
    depth = 0
    for i in range(code.index("<"), len(code)):
        depth += code[i] == "<"
        depth -= code[i] == ">"
        if depth == 0:
            return code[i + 1:].strip()
    return code


def closure(unit, by_name):
    """The helper chunks that the unit uses, directly or through each other, in the order of the file."""
    found, todo = {}, [unit]
    while todo:
        c = todo.pop()
        for name, group in by_name.items():
            for h in group:
                if h is not c and id(h) not in found and c.uses(name):
                    found[id(h)] = h
                    todo.append(h)
    order = {id(h): k for k, group in enumerate(by_name.values()) for h in group}
    return sorted(found.values(), key=lambda h: order[id(h)])


def take_rng(module):
    """The statement that binds Rng in the module function, cut out of it (the lines of its body)."""
    start = next((i for i, x in enumerate(module) if "py::class_<cora::Rng>" in x), None)
    if start is None:
        return None
    # the statement ends at the line before the first preprocessor line that follows it
    stop = next(i for i in range(start, len(module))
                if module[i].rstrip().endswith(");") and module[i + 1].startswith("#"))
    body = module[start:stop + 1]
    module[start:stop + 1] = ["    bind_rng(m);"]
    return body


# ------------------------------------------------------------------------------------- the files

def docstring(name, what):
    return [f"// {name} - {what}", "//", "// See also: bindings/bindings.h, bindings.cpp"]


def blocks_of(author):
    return [""] + ["// " + x for x in author] + ["", "// CORA.cpp only: the Python package has no CORA counterpart."]


def inline_of(chunk):
    """The chunk as a definition of a header: functions are inline."""
    lines = list(chunk.lines)
    at = next(i for i, x in enumerate(lines) if not x.startswith(("//", "template", "#")) and x.strip())
    head = " ".join(lines[at:]).split("{")[0]
    if "(" in head and not re.match(r"\s*(inline|static|class|struct|using)\b", lines[at]):
        lines[at] = "inline " + lines[at]
    return lines


def header(top, author, prelude, shared, calls):
    out = docstring("bindings", "what the binding files of the Python package share: includes, helpers, binders")
    out += blocks_of(author) + ["", "#pragma once", "", layout.BEGIN_MARKER, ""] + prelude + ["", NOLINT_BEGIN, ""]
    for k, c in enumerate(shared):
        out += ([""] if k else []) + inline_of(c)
    # the binders, one per class or module, called by PYBIND11_MODULE in bindings.cpp
    out += ["", "// The binders: each one registers one class or module of the package."]
    for k, name in enumerate(calls):
        out += (["", "// ... and the next ones, in the order of the module."] if k and k % 15 == 0 else []) \
            + [f"void {name}(py::module_ &m);"]
    out += ["", NOLINT_END, "", layout.END_MARKER, ""]
    return "\n".join(out)


def source(top, author, name, helpers, unit):
    x = name[5:]
    out = docstring(f"bind_{x}", f"the Python binding of {x.replace('_', ' ')}")
    out += blocks_of(author) + ["", layout.BEGIN_MARKER, "", '#include "global/python/bindings/bindings.h"', "",
                                NOLINT_BEGIN, ""]
    if helpers:
        out += [layout.AUX_MARKER, "", "namespace {", ""]
        for k, c in enumerate(helpers):
            out += ([""] if k else []) + c.lines
        out += ["", "} // namespace", ""]
    out += ["", layout.MAIN_MARKER, ""] + unit.lines + ["", NOLINT_END, "", layout.END_MARKER, ""]
    return "\n".join(out)


def remaining(top, lines, begin, module, calls, rng):
    # the module function and its calls stay; the rest moved into the binding files
    out = list(top) + [layout.BEGIN_MARKER, "", '#include "global/python/bindings/bindings.h"', "", NOLINT_BEGIN,
                       "", "", layout.MAIN_MARKER, ""] + list(module) + ["", NOLINT_END, "", layout.END_MARKER, ""]
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
