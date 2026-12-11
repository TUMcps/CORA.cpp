"""split_class_files - one purpose per source file of a class (#379), without changing its code

Splits the main file of a class (`src/<group>/<class>/<class>.cpp`) as docs/CONTRIBUTING.md says: the main
file keeps the constructors, the converting constructors that only forward go to conversions.cpp, the
very small functions to basic.cpp, the operators (also those defined inline in the class header or
in another file of the class) to operators.cpp, every other function to a file named as the function.
Every moved function keeps its code, its comment, its author block and its review stamp (the author
block of the main file), the helpers (`aux_*`) go with the function that uses them; a helper that
several files use is reported and left for a hand edit.

Syntax:
          python scripts/ci/split_class_files.py [--dry-run] [--all | CLASS_FOLDER ...]

Inputs:
          CLASS_FOLDER - a folder `src/<group>/<class>` whose main file is split
          --all - every class whose main file holds more than constructors

Outputs:
          the new files, the rewritten main file and header, and a line per function saying where it went

See also: scripts/ci/layout.py, tests/global/test_coding_conventions.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   01-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import os
import re
import subprocess
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layout  # noqa: E402


ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

# the names of shape, dimension and kind queries (small by nature)
QUERY = re.compile(r"shape|dim|rank|size|count|^num_|^kind$|^source$|^is_")

# the set classes that a conversion may return, and the operations that other classes have a file for
SET_TYPES = set()
OPERATIONS = {}

# more files of a class folder with members of the class: read with the main file, deleted after
MEMBER_SOURCES = {"src/global/tensor": ["src/global/tensor/derived.cpp"]}

# the folders that follow the rule: all of src/, but the exemptions of the convention check (one list there)
CLASS_ROOTS = ("src/",)
EXEMPT = ("src/global/backend/", "src/global/oracle/", "src/global/plot/", "src/global/python/")  # CLASS_EXEMPT in
# tests/global/test_coding_conventions.py gives each one its reason

# the groups whose class folders stand one level deeper (NESTED_GROUPS of the convention check)
NESTED_GROUPS = ("src/nn/rl/",)


def in_class_folder(parts):
    """Whether a path (split at /) is a file directly in a class folder (one level deeper in a nested group)."""
    return len(parts) == (5 if "/".join(parts[:3]) + "/" in NESTED_GROUPS else 4)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    # the set classes (a conversion to one of them keeps its own file)
    for name in class_folders():
        found = re.search(r"\b(\w+)::\1\(", read(f"{name}/{os.path.basename(name)}.cpp"))
        if found and name.startswith("src/cont_set/"):
            SET_TYPES.add(found.group(1))
# the operations that other classes have a file for
    for name in tracked("src"):
        parts = name.split("/")
        covered = name.startswith(CLASS_ROOTS) and not name.startswith(EXEMPT)
        if name.endswith(".cpp") and covered and in_class_folder(parts) and parts[-1][:-4] != parts[-2]:
            OPERATIONS.setdefault(parts[-1][:-4], set()).add(parts[-2])
    folders = args.folders or (class_folders() if args.all else [])
    status = 0
    for folder in folders:
        try:
            plan = Plan(folder.rstrip("/"))
        except Problem as why:
            print(f"{folder}: skipped: {why}")
            status = 1
            continue
# a plan that cannot be made leaves the files alone
        plan.report()
        if not args.dry_run:
            try:
                plan.write()
            except Problem as why:
                print(f"{folder}: not written: {why}")
                status = 1
                continue
            plan.flush()
    return status


class Problem(Exception):
    """A class that the script leaves alone, with the reason."""


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8", newline="") as handle:
        return handle.read()


def write(path, text):
    full = os.path.join(ROOT, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def class_folders():
    """The class folders whose main file holds more than constructors, operators or small functions."""
    names = subprocess.run(["git", "ls-files", "src"], capture_output=True, text=True, check=True, cwd=ROOT)
    found = []
    for name in names.stdout.split("\n"):
        parts = name.split("/")
        if name.endswith(".cpp") and name.startswith(CLASS_ROOTS) and not name.startswith(EXEMPT) \
                and in_class_folder(parts) and parts[-1][:-4] == parts[-2] and "private" not in parts:
            found.append("/".join(parts[:-1]))
    return found


# ------------------------------------------------------------------------------ parsing a C++ file

FUNCTION = re.compile(r"([~\w:]*operator\s*[^\s\w(]+|[~\w:]+)\s*\(")


class Item:
    """A top-level definition below MAIN: its comment lines above, its lines, its name and head."""

    def __init__(self, comment, lines, name, head, span=None):
        self.comment, self.lines, self.name, self.head, self.span = comment, lines, name, head, span
        self.kind = None  # main, conversions, basic, operators, own or free
        self.extra_includes = []
        self.author = []  # the author block lines of the file the item comes from
        self.source = None  # the file it comes from
        self.helpers = set()

    def text(self):
        return "\n".join(self.comment + self.lines)

    def short(self):
        return self.name.split("::")[-1]


def blank_code(lines):
    """The lines with comments and string literals blanked (the code of the file)."""
    return [code for code, _ in layout.scan(lines, "cpp")]


def definitions(lines, first, last):
    """The Items of lines[first:last]: a definition starts at a line without indentation, ends where its
    braces close; the comment lines above it belong to it, a section line (`// Title ---`) to nobody."""
    code = blank_code(lines)
    items, depth, current, comment, start = [], 0, None, [], 0
    for i in range(first, last):
        text = code[i]
        if current is None:
            if not lines[i].strip():
                comment = []
                continue
            if layout.SECTION.match(lines[i]) or lines[i].startswith("// Private helpers:") or \
                    re.match(r"^// .*-{10,}$", lines[i]):
                comment = []
                continue
# a comment line belongs to the definition under it
            if lines[i].startswith("//"):
                start = start if comment else i
                comment.append(lines[i])
                continue
            if lines[i].startswith(("}", "namespace", "using ")):
                comment = []
                continue
            start = start if comment else i
            current = []
        current.append(lines[i])
        depth += text.count("{") - text.count("}")
        if depth == 0 and text.rstrip().endswith(("}", ";")):
            head = " ".join(blank_code(current)).split("{")[0]
# a struct, a function or a constant
            m = FUNCTION.search(head)
            kind = re.match(r"\s*(?:template\s*<[^>]*>\s*)?(?:struct|class|enum class|enum)\s+([\w:]+)", head)
            if kind:
                item = Item(comment, current, kind.group(1), head, (start, i))
                item.kind = "main"
            elif m:
                item = Item(comment, current, m.group(1), " ".join(x.strip() for x in current), (start, i))
            elif re.search(r"(\w+)\s*(?:=|\{|\[)", " ".join(blank_code(current))):
                name = re.search(r"(\w+)\s*(?:=|\{|\[)", " ".join(blank_code(current))).group(1)
                item = Item(comment, current, name, head, (start, i))
                item.kind = "main"  # a constant or a variable
            else:
                raise Problem(f"line {i + 1}: a definition without a name: {current[0]}")
            items.append(item)
            current, comment = None, []
    return items


class Main:
    """The pieces of a main file: header blocks, includes, auxiliary chunks, definitions."""

    def __init__(self, path):
        self.path = path
        self.lines = read(path).split("\n")
        lines = self.lines
        self.blocks = layout.read_header(lines, "//")
        at = layout.marker_lines(lines, "cpp")
        if len(at["BEGIN"]) != 1 or len(at["MAIN"]) != 1 or len(at["END"]) != 1:
            raise Problem("no BEGIN, MAIN and END markers")
        self.begin, self.main, self.end = at["BEGIN"][0], at["MAIN"][0], at["END"][0]
        self.aux = at["AUXILIARY"][0] if at["AUXILIARY"] else None
        namespace = next((i for i in range(self.begin, self.main) if lines[i].startswith("namespace cora")), None)
        if namespace is None:
            raise Problem("no `namespace cora::<module> {`")
        self.namespace = namespace
        self.ns_name = re.match(r"namespace (cora[\w:]*)", lines[namespace]).group(1)  # cora::sets, cora::dynamics, ...
        self.includes = [x for x in lines[self.begin + 1:namespace] if x.strip()]
        self.include_groups = trim_blank(lines[self.begin + 1:namespace])
# the definitions below MAIN and the helpers above it
        self.items = definitions(lines, self.main + 1, self.end)
        self.helpers = self.read_helpers()
# an aux_ function defined below MAIN (static) is a helper like those of the anonymous namespace
        for item in [x for x in self.items if x.short().startswith("aux_") and x.head.lstrip().startswith("static")]:
            self.items.remove(item)
            text = "\n".join(item.comment + [item.lines[0].replace("static ", "", 1)] + item.lines[1:])
            self.helpers.append(({item.short()}, text))
        rest = list(self.blocks[1:])
        self.author = rest.pop(0).texts if rest and rest[0].texts[0].startswith("Authors:") else []
        self.tags = rest.pop(0).texts if rest and layout.TAG_START.match(rest[0].texts[0]) else []
        for item in self.items:
            item.author, item.source = self.author, path

    def absorb(self, other):
        """The functions, helpers and includes of another file of the class, with their own author blocks."""
        clash = {n for names, _ in self.helpers for n in names} & {n for names, _ in other.helpers for n in names}
        if clash:
            raise Problem(f"{other.path}: the helpers {sorted(clash)} are defined in both files")
        self.helpers += other.helpers
        self.items += other.items
        known = set(self.include_groups)
        self.include_groups += [x for x in other.include_groups if x.strip() and x not in known]

    def read_helpers(self):
        """The chunks of the anonymous namespace, split at empty lines at depth one: [(names, text)]."""
        if self.aux is None:
            return []
        first = next((i for i in range(self.aux, self.main) if self.lines[i] == "namespace {"), None)
        last = max((i for i in range(self.aux, self.main) if self.lines[i].startswith("} // namespace")), default=None)
        if first is None or last is None:
            raise Problem("the AUXILIARY section is no anonymous namespace")
        chunks, current, depth = [], [], 0
        inner = self.lines[first + 1:last] + [""]
        code = blank_code(inner)
        for line, text in zip(inner, code, strict=True):
            depth += text.count("{") - text.count("}")
            if line.strip() or depth > 0:  # an empty line inside braces does not end the chunk
                current.append(line)
            elif current:
                chunks.append(current)
                current = []
        # a chunk of only comment lines belongs to the next one
        merged, pending = [], []
        for chunk in chunks:
            if all(x.startswith("//") for x in chunk):
                pending += chunk
            else:
                merged.append(pending + chunk)
                pending = []
        return [(declared(c), "\n".join(c)) for c in merged]


def declared(chunk):
    """The names that an auxiliary chunk defines: functions, types, aliases and constants."""
    lines = chunk if isinstance(chunk, list) else chunk.split("\n")
    names = set()
    for part in definitions(lines, 0, len(lines)):
        names.add(part.name)
    code = "\n".join(blank_code(lines))
    names |= set(re.findall(r"\busing\s+(\w+)\s*=", code))
    names |= set(re.findall(r"\b(k[A-Z]\w*)\b\s*(?:=|\{|\[)", code))
    return names


def uses(text, name):
    return re.search(rf"(?<![\w:.>])(?<!->){re.escape(name)}\b", "\n".join(blank_code(text.split("\n")))) is not None


# ------------------------------------------------------------------------------- classifying

class Plan:
    """What happens to the functions of one class folder."""

    def __init__(self, folder):
        self.folder = folder
        self.pending = {}
        self.type_headers = {}
        self.cls = os.path.basename(folder)
        self.main = Main(f"{folder}/{self.cls}.cpp")
        # a member source that an earlier run already split away is gone: nothing to absorb
        self.absorbed = [path for path in MEMBER_SOURCES.get(folder, [])
                         if os.path.exists(os.path.join(ROOT, path))]
        for path in self.absorbed:
            self.main.absorb(Main(path))
        self.type = self.type_name()
        self.header_path = self.find_header()
        self.header_items = self.read_header_operators()
        self.other_operators = self.read_other_operators()
        for item in self.main.items:
            item.kind = self.classify(item)
        self.assign_helpers()

    def type_name(self):
        """The class name as the main file writes it: the one named as the folder, else the name before
        :: of the first constructor."""
        for item in self.main.items:
            parts = item.name.split("::")
            if len(parts) >= 2 and parts[-2].lower() == self.cls.replace("_", "").lower():
                return parts[-2]
# else the first constructor, else the first member
        for item in self.main.items:
            parts = item.name.split("::")
            if len(parts) >= 2 and parts[-1].lstrip("~") == parts[-2]:
                return parts[-2]
        for item in self.main.items:
            parts = item.name.split("::")
            if len(parts) >= 2:
                return parts[-2]
        raise Problem("no member function found")

# the header of the class: in its folder or beside it
    def find_header(self):
        root = self.folder.split("/")
        inside = f"include/cora/{'/'.join(root[1:])}/{self.cls}.h"
        beside = f"include/cora/{'/'.join(root[1:-1])}/{self.cls}.h"
        for candidate in (inside, beside):
            if os.path.exists(os.path.join(ROOT, candidate)):
                return candidate
        return None

    def classify(self, item):
        if item.kind == "main":
            return "main"
        parts = item.name.split("::")
        short = parts[-1]
# an operator, a constructor, a named constructor, a free function, a member
        if "operator" in short and short != "operator=":
            return "operators"
        if len(parts) >= 2 and short.lstrip("~") == parts[-2]:
            return "conversions" if self.forwards(item) else "main"
        if self.named_constructor(item) or short == "operator=":
            return "main"
        if len(parts) < 2:
            return "free"
        return "basic" if self.is_basic(item) else "own"

    def is_basic(self, item):
        """An accessor, a shape or dimension query, a one-liner: small and no operation of its own."""
        if layout.small_statements("\n".join(blank_code(item.lines))) > layout.BASIC_MAX_STATEMENTS:
            return False
        returns = re.sub(r"^(?:const\s+|inline\s+|static\s+)*", "", item.head.split(item.name)[0].strip())
        if re.sub(r"[\s&*]", "", returns.replace("const", "")) in SET_TYPES - {self.type}:
            return False  # a conversion to another set class has an algorithm of its own
        if OPERATIONS.get(item.short(), set()) - {self.cls}:
            return False  # another class has a file for an operation of this name: it is an operation
        if QUERY.search(item.short()):
            return True
        if re.search(r"\b(for|while)\b", "\n".join(blank_code(item.lines))):
            return False  # a loop is an algorithm, unless it answers a shape query
        body = "\n".join(blank_code(item.lines)).split("{", 1)[-1]
        words = "std::move|static_cast|int64_t|size_t|double|int|if|for|while|return|sizeof"
        body = re.sub(rf"\b(?:{words})\s*(<[^>]*>)?\(", "(", body)
        return len(re.findall(r"\w\s*\(", body)) <= 2

    def named_constructor(self, item):
        parts = item.name.split("::")
        if len(parts) != 2 or not re.match(rf"^{re.escape(parts[0])}\s+{re.escape(item.name)}\b", item.head):
            return False
        if not self.header_path:
            return False
        return re.search(rf"\bstatic\b[^;{{]*\b{re.escape(parts[1])}\s*\(", read(self.header_path)) is not None

    def forwards(self, item):
        """A converting constructor that only delegates to a method of the other representation."""
        flat = " ".join(x.strip() for x in item.lines)
        return re.search(rf":\s*{re.escape(self.type)}\(\s*\w+\.\w+\([^()]*\)\s*\)\s*\{{\}}$", flat) is not None

    def read_header_operators(self):
        """The inline operators of the class header: [(declaration lines, definition Item)]."""
        if not self.header_path:
            return []
        lines = read(self.header_path).split("\n")
        code = blank_code(lines)
        found, i = [], 0
        while i < len(lines):
            if lines[i].startswith("inline ") and re.search(r"\boperator\s*[^\s\w(]+\s*\(", code[i]):
                j, depth, seen = i, 0, False
                while j < len(lines):
                    depth += code[j].count("{") - code[j].count("}")
                    seen = seen or "{" in code[j]
                    if seen and depth == 0:
                        break
                    j += 1
# the doc comment above the operator belongs to it
                comment = []
                k = i - 1
                while k >= 0 and lines[k].startswith("///") or (k >= 0 and lines[k].startswith("// ") and k == i - 1):
                    comment.insert(0, lines[k])
                    k -= 1
                body = lines[i:j + 1]
                head = " ".join(blank_code(body)).split("{")[0]
                m = FUNCTION.search(head)
                item = Item(comment, [x.replace("inline ", "", 1) if n == 0 else x for n, x in enumerate(body)],
                            m.group(1), " ".join(x.strip() for x in body))
# the operator leaves the header as a declaration
                item.kind = "operators"
                item.span = (k + 1, j + 1)
                item.author, item.source = self.header_author(lines), self.header_path
                found.append(item)
                i = j + 1
            else:
                i += 1
        return found

    @staticmethod
    def header_author(lines):
        rest = layout.read_header(lines, "//")[1:]
        return rest[0].texts if rest and rest[0].texts[0].startswith("Authors:") else []

    def read_other_operators(self):
        """The operators defined in the other files of the folder: [(path, Item)]."""
        out = []
        listing = subprocess.run(["git", "ls-files", self.folder], capture_output=True, text=True, cwd=ROOT).stdout
        for path in listing.split("\n"):
            if not path.endswith(".cpp") or not in_class_folder(path.split("/")) or path.endswith(f"/{self.cls}.cpp") \
                    or path.endswith("/operators.cpp") or "/private/" in path:
                continue
            try:
                parsed = Main(path)
            except Problem:
                continue
            for it in parsed.items:
                if "operator" not in it.short() or it.short() == "operator=":
                    continue
                if any(uses(it.text(), n) for names, _ in parsed.helpers for n in names):
                    print(f"   HAND: {it.name} of {path} uses a helper of its file; give it a named function")
                    continue
                out.append((path, it))
        return out

    # ------------------------------------------------------------------ the helpers

    def assign_helpers(self):
        """The helper chunks each destination file needs, with the helpers they use in turn."""
        self.needed = {}
        everything = [(it, it.text()) for it in self.main.items] + \
            [(it, it.text()) for it in self.header_items]
        for item, text in everything:
            item.helpers = self.closure(text)
        self.shared, self.shared_chunks = [], []
# which destination files use each helper
        users = {}
        for item, _ in everything:
            if item.kind == "main":
                dest = "main"
            elif item.kind in ("basic", "operators", "conversions"):
                dest = item.kind
            else:
                dest = item.short()
            for k in item.helpers:
                users.setdefault(k, set()).add(dest)
        for k, dests in users.items():
            if len(dests) > 1:
                self.shared.append((sorted(self.main.helpers[k][0]), sorted(dests)))
                self.shared_chunks.append((self.main.helpers[k][0], sorted(dests), k))

    def emit(self, path, text):
        """Keeps a file to write until every file of the class was made (a failure leaves nothing)."""
        self.pending[path] = text

    def flush(self):
        for path, text in self.pending.items():
            write(path, text)
        for path in self.absorbed:
            os.remove(os.path.join(ROOT, path))

    def share_types(self, items):
        """A struct that the main file defines and moved code uses goes into private/priv_<name>.h."""
        for it in [x for x in items if x.kind == "main" and re.match(r"\s*(?:struct|class)\b", x.head)]:
            short = it.name.split("::")[-1]
            # the code that moved reaches the struct through a member, not by its name: every file includes it
            users = [x for x in items if x is not it and x.kind not in ("main", "moved")]
            if not users:
                continue
            name = "priv_" + snake(short)
            path = f"{self.folder}/private/{name}"
            what = f"the type {it.name} of {self.type}, which several files use"
            doc = [f"// {name} - {what}", "//", f"// See also: {self.cls}"]
            out = doc + [""] + ["// " + x for x in self.main.author] + ["", "#pragma once", "", layout.BEGIN_MARKER, "",
                  f'#include "{self.header_path[8:]}"'] + [f'#include "{self.folder[4:]}/private/{n}.h"'
                  for t, n in self.type_headers.items() if re.search(rf"\b{t}\b", it.text())] \
                + ["", f"namespace {self.main.ns_name} {{", ""] \
                + it.comment + it.lines \
                + ["", f"}} // namespace {self.main.ns_name}", "", layout.END_MARKER, ""]
            self.emit(path + ".h", "\n".join(out))
            it.kind = "moved"
            self.type_headers[short] = name
            for x in items:
                if x.kind != "moved":
                    x.extra_includes.append(f'#include "{self.folder[4:]}/private/{name}.h"')

    def share_helpers(self):
        """A helper that several files use becomes the private/priv_<name> files of the folder: the
        types and the declarations in the header, the functions in the source (aux_x becomes priv_x)."""
        everything = self.main.items + self.header_items + [it for _, it in self.other_operators]
        renames, files, merged = {}, {}, set()
        for names, _, k in self.shared_chunks:
            chunk = self.main.helpers[k][1]
            parts = definitions(chunk.split("\n"), 0, len(chunk.split("\n")))
            functions = [p for p in parts if p.name.startswith("aux_")]
            if not functions:
                # types, templates and constants only: a header named after the first of them
                first = next((p.name for p in parts if p.name), None) or sorted(names)[0]
                files[k] = "priv_" + snake(first.lstrip("k") if re.match(r"k[A-Z]", first) else first)
                continue
            files[k] = "priv_" + functions[0].name[4:]
            renames.update({p.name: "priv_" + p.name[4:] for p in functions})
            # overloads in two chunks (one per argument type) share one file
            twin = next((j for j in files if j != k and files[j] == files[k] and j not in merged), None)
            if twin is not None:
                names0, text0 = self.main.helpers[twin]
                self.main.helpers[twin] = (names0 | names, text0 + "\n\n" + chunk)
                merged.add(k)
                continue
            if os.path.exists(os.path.join(ROOT, f"{self.folder}/private/{files[k]}.cpp")):
                raise Problem(f"{self.folder}/private/{files[k]}.cpp exists already")

# aux_x becomes priv_x wherever it is used
        def rename(text):
            for old, nw in renames.items():
                text = re.sub(rf"\b{old}\b", nw, text)
            return text

        self.main.helpers = [(n, rename(t)) for n, t in self.main.helpers]
        for it in everything:
            for k in sorted(set(it.helpers) & set(files)):
                it.helpers.discard(k)
                it.extra_includes.append(f'#include "{self.folder[4:]}/private/{files[k]}.h"')
            it.lines = [rename(x) for x in it.lines]
            it.comment = [rename(x) for x in it.comment]
        for _, _, k in self.shared_chunks:
            if k in merged:
                continue
            chunk = rename(self.main.helpers[k][1])
            # the other shared helpers that this one names: their headers
            others = sorted(files[j] for j in files if j != k and files[j] != files[k] and any(
                uses(chunk, renames.get(n, n)) for n in self.main.helpers[j][0]))
            self.emit(f"{self.folder}/private/{files[k]}.h", self.private_header(files[k], chunk, others))
            lines = chunk.split("\n")
            parts = [p for p in definitions(lines, 0, len(lines)) if p.name.startswith("priv_")]
            if all(p.lines[0].startswith("template") for p in parts):
                continue  # a template is defined in its header
            if "checks.on()" in chunk:  # private code never checks: the file stands beside the operations
                self.emit(f"{self.folder}/{files[k]}.cpp", self.checked_source(files[k], chunk, others, parts[0]))
            else:
                self.emit(f"{self.folder}/private/{files[k]}.cpp", self.private_source(files[k], chunk, others))

    def checked_source(self, name, chunk, others, part):
        """The source of a shared helper that checks its input: a file of the folder, not of private/."""
        lines = chunk.split("\n")
        body = []
        for p in definitions(lines, 0, len(lines)):
            if p.name.startswith("priv_"):
                body += ([""] if body else []) + p.comment + p.lines
        doc = self.docstring(name, f"a helper of the functions of {self.type} that checks its input", [part])
        private = f"{self.folder[4:]}/private"
        extra = [f'#include "{private}/{name}.h"'] + [f'#include "{private}/{o}.h"' for o in others]
        includes = self.includes_for("\n".join(body), extra)
        return self.code_file(doc, self.main.author, self.tags_for([part]), includes, [], body)

    def private_header(self, name, chunk, others=()):
        """The header: the types as they are, a declaration per function."""
        body = []
        lines = chunk.split("\n")
        for part in definitions(lines, 0, len(lines)):
            text = part.comment + part.lines
            if part.name.startswith("priv_") and part.lines[0].startswith("template"):
                body += text + [""]
            elif part.name.startswith("priv_"):
                head = " ".join(x.strip() for x in part.lines).split("{")[0].strip().rstrip(";") + ";"
                if "(" not in head:  # a variable is declared extern, its value stays in the source
                    head = "extern " + head.split("=")[0].strip().rstrip(";") + ";"
                body += part.comment + [head, ""]
            else:
                body += text + [""]
        out = [f"// {name} - a helper of the functions of {self.type} that several files share", "//",
               f"// See also: {name}.cpp", ""] + ["// " + x for x in self.main.author] + ["", "#pragma once", "",
               layout.BEGIN_MARKER, "", f'#include "{self.header_path[8:]}"'] \
            + [x for x in self.includes_for(chunk, [f'#include "{self.folder[4:]}/private/{o}.h"' for o in others])
               if x != f'#include "{self.header_path[8:]}"'] \
            + ["", f"namespace {self.main.ns_name} {{", ""] \
            + body + [f"}} // namespace {self.main.ns_name}", "", layout.END_MARKER, ""]
        return "\n".join(out)

    def private_source(self, name, chunk, others=()):
        """The source: the functions of the chunk (its types stay in the header)."""
        lines = chunk.split("\n")
        body = []
        for part in definitions(lines, 0, len(lines)):
            if part.name.startswith("priv_"):
                body += ([""] if body else []) + part.comment + part.lines
        out = [f"// {name} - a helper of the functions of {self.type} that several files share", "//",
               f"// See also: {name}.h", ""] + ["// " + x for x in self.main.author] + [
               "", "// CORA.cpp only: a helper of the C++ class, shared by its files", "", layout.BEGIN_MARKER, "",
               f'#include "{self.folder[4:]}/private/{name}.h"', ""] + self.includes_for(
                   "\n".join(body), [f'#include "{self.folder[4:]}/private/{o}.h"' for o in others]) \
            + ["", f"namespace {self.main.ns_name} {{", "", "", layout.MAIN_MARKER, ""] + body \
            + ["", f"}} // namespace {self.main.ns_name}", "", layout.END_MARKER, ""]
        return "\n".join(out)

    def closure(self, text):
        """The indices of the helper chunks that the text uses, transitively."""
        found, todo = set(), [text]
        while todo:
            current = todo.pop()
            for k, (names, chunk) in enumerate(self.main.helpers):
                if k not in found and any(uses(current, n) for n in names):
                    found.add(k)
                    todo.append(chunk)
        return found

    # ------------------------------------------------------------------ reporting

    def report(self):
        print(f"== {self.folder}")
        for item in self.main.items + self.header_items:
            print(f"   {item.kind:12} {item.name}")
        for path, item in self.other_operators:
            print(f"   operators    {item.name}   (from {path})")
        for names, dests in self.shared:
            print(f"   SHARED helper {names} used by {dests}")

    # ------------------------------------------------------------------ writing

    def write(self):
        """The new files, the rewritten main file, the header without inline operators, the files
        that lost their operators."""
        if all(it.kind == "main" for it in self.main.items) and not self.header_items and not self.other_operators:
            return  # the class follows the rule already
        items = self.main.items
        self.type_headers = {}
        self.share_types(items)
        self.share_helpers()
        groups = {"basic": [i for i in items if i.kind == "basic"],
                  "conversions": [i for i in items if i.kind == "conversions"],
                  "operators": [i for i in items if i.kind == "operators"] + self.header_items
                  + [it for _, it in self.other_operators]}

        taken = {os.path.basename(x) for x in tracked(self.folder)}
        for kind in ("basic", "conversions", "operators"):
            if groups[kind] and f"{kind}.cpp" in taken:
                raise Problem(f"{kind}.cpp exists already")
# one file per function, its overloads together
        owns = {}
        for it in items:
            if it.kind in ("own", "free"):
                owns.setdefault(self.file_name(it), []).append(it)
        private = {os.path.basename(x) for x in tracked(self.folder + "/private")}
        for name, group in owns.items():
            where = private if group[0].kind == "free" and name.startswith("priv_") else taken
            if f"{name}.cpp" in where:
                raise Problem(f"{name}.cpp exists already; {group[0].name} needs another name")
        moved_tags = set()
        # one file per function (its overloads together); a private function in private/
        for name, group in owns.items():
            tags = self.tags_for(group)
            moved_tags |= {t for t in tags if t.startswith("CORA: ")}
            folder = self.folder + ("/private" if group[0].kind == "free" and name.startswith("priv_") else "")
            self.emit(f"{folder}/{name}.cpp", self.own_file(group, tags))
        for kind in ("basic", "conversions", "operators"):
            if groups[kind]:
                tags = self.tags_for(groups[kind], kind)
                moved_tags |= {t for t in tags if t.startswith("CORA: ")}
                self.emit(f"{self.folder}/{kind}.cpp", self.grouped_file(kind, groups[kind], tags))
        # a class without an out-of-line constructor has no main file (#402)
        if any(it.kind == "main" for it in self.main.items):
            self.emit(self.main.path, self.main_file(moved_tags))
        else:
            self.absorbed.append(self.main.path)
        # the header declares the operators, the other files lose theirs
        if self.header_items:
            self.rewrite_header()
        by_path = {}
        for path, it in self.other_operators:
            by_path.setdefault(path, []).append(it)
        for path, drop in by_path.items():
            self.remove_items(path, drop)

    def file_name(self, item):
        """The file of a function: its name; for a class that shares the folder, with the class before it."""
        owner = item.name.split("::")[0] if "::" in item.name else self.type
        name = item.short().lower() if item.short().isupper() or len(item.short()) == 1 else item.short()
        return name if owner == self.type else snake(owner) + "_" + name

    # ------------------------------------------------------------------ tags

    def tags_for(self, items, kind=None):
        """The CORA block of a new file: CORA.cpp only, since the main file and the class header keep the
        tags of CORA's files."""
        reasons = {"conversions": "the converting constructors only forward to the other set class",
                   "operators": "the operators forward to the named operations",
                   "basic": "the small members of the class"}
        return [f"CORA.cpp only: {reasons.get(kind, f'a member of {self.type}, split from {self.cls}.cpp')}"]

    def header_tags(self):
        if not self.header_path:
            return []
        blocks = layout.read_header(read(self.header_path).split("\n"), "//")
        return [t for b in blocks[1:] for t in b.texts if t.startswith("CORA: ")]

    # ------------------------------------------------------------------ the files

    def includes_for(self, text, extra=()):
        """The includes of the main file that the code of the new file can use, with the extra ones in
        the first group (clang-format sorts them)."""
        keep = []
        # the private headers of the types that the text names
        extra = list(extra) + [f'#include "{self.folder[4:]}/private/{n}.h"' for n in self.type_headers.values()]
        extra = sorted(set(extra))
        for line in self.main.include_groups:
            m = re.match(r'#include "cora/(?:[\w]+/)*(\w+)/\1\.h"', line)
            if m and m.group(1) != self.cls and camel(m.group(1)) not in text and m.group(1) not in text:
                continue
            keep.append(line)
        if extra:
            at = next((i for i, x in enumerate(keep) if not x.strip()), len(keep))
            keep[at:at] = sorted(extra)
        return trim_blank(keep)

    def code_file(self, doc, author, tags, includes, helpers, body):
        """The text of a file: the header blocks, BEGIN CODE, includes, the helpers, MAIN, the body."""
        out = list(doc)
        if author:
            out += [""] + ["// " + x for x in author]
        if tags:
            out += [""] + ["// " + x for x in tags]
        out += ["", layout.BEGIN_MARKER, ""] + includes + ["", f"namespace {self.main.ns_name} {{", ""]
# the helpers go into an anonymous namespace under AUXILIARY
        if helpers:
            out += [layout.AUX_MARKER, "", "namespace {", ""]
            for k, chunk in enumerate(helpers):
                out += ([""] if k else []) + chunk.split("\n")
            out += ["", "} // namespace", "", ""]
        else:
            out += [""]
        out += [layout.MAIN_MARKER, ""] + body + ["", f"}} // namespace {self.main.ns_name}", "", layout.END_MARKER, ""]
        return "\n".join(out)

    def helper_texts(self, items):
        used = sorted(set().union(*[it.helpers for it in items])) if items else []
        return [self.main.helpers[k][1] for k in used]

# the text of the file of one function and its overloads
    def own_file(self, group, tags):
        name = self.file_name(group[0])
        owner = group[0].name.split("::")[0] if "::" in group[0].name else self.type
        doc = self.docstring(name, f"the {group[0].short()} of {owner}", group)
        body = []
        for k, it in enumerate(group):
            body += ([""] if k else []) + it.comment + it.lines
        text = "\n".join(body)
        extra = sorted({x for it in group for x in it.extra_includes})
        includes = self.includes_for(text, extra)
        return self.code_file(doc, group[0].author, tags, includes, self.helper_texts(group), body)

    def grouped_file(self, kind, items, tags):
        what = {"basic": f"the small functions of {self.type}: accessors and shape queries",
                "conversions": f"the constructors of {self.type} that only forward to another set class",
                "operators": f"the operators of {self.type}"}[kind]
        doc = [f"// {kind} - {what}", "//", f"// See also: {self.cls}"]
# the functions one after the other: a banner and an author block each, but for conversions
        body, text = [], ""
        for k, it in enumerate(items):
            if kind == "conversions":
                body += ([""] if k else []) + it.comment + it.lines
            else:
                name = it.short() if kind == "basic" else it.short().split("::")[-1]
                body += (["", ""] if k else []) + [layout.banner(name)] + ["// " + x for x in it.author] + [""] \
                    + it.comment + it.lines
            text += it.text()
        author = self.main.author if kind == "conversions" else []
        extra = sorted({x for it in items for x in it.extra_includes})
        return self.code_file(doc, author, tags, self.includes_for(text, extra), self.helper_texts(items), body)

    def docstring(self, name, what, items):
        """The docstring of a file of one function, made from its signature."""
        it = items[0]
        params = signature_params(it.head, it.name)
        ret = it.head.split(it.name)[0].replace("static", "").replace("inline", "").strip()
        args = ", ".join(p[1] for p in params)
        owner = it.name.split("::")[0] if "::" in it.name else ""
        call = f"{owner}::{name}({args})" if (owner and self.is_static(it)) else f"{self.var()}.{name}({args})"
        call = f"{name}({args})" if not owner else call
        out = f"res = {call};" if ret and ret != "void" else f"{call};"
        doc = [f"// {name} - {what}", "//", "// Syntax:", f"//           {out}", "//", "// Inputs:"]
        doc += [f"//           {p} - {describe(t)}" for t, p in params] or ["//           -"]
        result = f"res - {describe(ret)}" if ret and ret != "void" else "-"
        doc += ["//", "// Outputs:", f"//           {result}"]
        doc += ["//", f"// See also: {self.cls}"]
        return doc

    def var(self):
        return "".join(w[0] for w in self.cls.split("_")).upper()[:1] or "S"

    def is_static(self, item):
        return self.header_path is not None and re.search(
            rf"\bstatic\b[^;{{]*\b{re.escape(item.short())}\s*\(", read(self.header_path)) is not None

    # ------------------------------------------------------------------ the main file

    def main_file(self, moved_tags):
        """The main file without the moved items, helpers and tags."""
        m = self.main
        keep = [it for it in m.items if it.kind == "main"]
        used = sorted(set().union(*[it.helpers for it in keep])) if keep else []
        helpers = [m.helpers[k][1] for k in used]
        doc = self.main_doc(keep)
        tags = [t for t in m.tags if t not in moved_tags]
        if not any(t.startswith("CORA: ") for t in tags):
            tags = [t for t in tags if not t.startswith("CORA authors:")] or [
                f"CORA.cpp only: the constructors of the C++ class {self.type}"]
        body = []
        for k, it in enumerate(keep):
            body += ([""] if k else []) + it.comment + it.lines
        text = "\n".join(body)
        extra = sorted({x for it in keep for x in it.extra_includes})
        return self.code_file(doc, m.author, tags, self.includes_for(text, extra), helpers, body)

    def main_doc(self, keep):
        """The docstring of the main file: the constructors of the class; the Syntax forms of the
        functions that moved are dropped."""
        m = self.main
        doc = list(m.lines[m.blocks[0].start:m.blocks[0].end])
        moved = {it.short() for it in m.items if it.kind != "main"} | {it.short() for it in self.header_items}
        out, in_syntax = [], False
        for line in doc:
            if line.startswith("// Syntax:"):
                in_syntax = True
            elif line.startswith("// ") and not line.startswith("//  ") and line[3:4].strip():
                in_syntax = False
            if in_syntax and line.startswith("//           "):
                forms = [f for f in re.split(r"   +", line[3:].strip())
                         if not any(re.search(rf"[.:>]{re.escape(n)}\(", f) for n in moved)]
                if not forms:
                    continue
                line = "//           " + "   ".join(forms)
            out.append(line)
# the name line says constructors
        first = out[0].split(" - ", 1)
        if "constructor" not in first[1]:
            out[0] = f"{first[0]} - the constructors of {self.type}"
        return out

    def rewrite_header(self):
        lines = self.pending.get(self.header_path, read(self.header_path)).split("\n")
        for it in sorted(self.header_items, key=lambda x: -x.span[0]):
            first, last = it.span
            decl = " ".join(x.strip() for x in it.lines).split("{")[0].rstrip() + ";"
            lines[first:last] = it.comment + [decl]
        self.emit(self.header_path, "\n".join(lines))

# an operator leaves the file that defined it
    def remove_items(self, path, drop):
        lines = self.pending.get(path, read(path)).split("\n")
        for it in sorted(drop, key=lambda x: -x.span[0]):
            first, last = it.span
            while last + 1 < len(lines) and not lines[last + 1].strip():
                last += 1
            del lines[first:last + 1]
        self.emit(path, "\n".join(lines))


OPERATOR_METHODS = {"+": ["plus"], "-": ["minus", "uminus"], "*": ["mtimes", "times"], "/": ["rdivide"],
                    "&": ["and_"], "|": ["or_"], "==": ["isequal"], "!=": ["isequal"], "<<": ["display"],
                    "<": ["lt"], "<=": ["le"]}


def snake(name):
    return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name).lower()


def trim_blank(lines):
    """The lines without empty lines at both ends and without runs of empty lines."""
    out = []
    for x in lines:
        if x.strip() or (out and out[-1].strip()):
            out.append(x)
    while out and not out[-1].strip():
        out.pop()
    return out


def normal(name):
    """A name for comparing a C++ function with a CORA file: lowercase, no underscores, no `impl`."""
    name = re.sub(r"_impl$", "", name).rstrip("_")
    return name.replace("_", "").lower()


def camel(name):
    return "".join(w.capitalize() for w in name.split("_"))


def tracked(folder):
    out = subprocess.run(["git", "ls-files", folder], capture_output=True, text=True, cwd=ROOT).stdout
    return [x for x in out.split("\n") if x]


def signature_params(head, name):
    """[(type, name)] of the parameters in the head of a definition."""
    inner = head[head.index(name) + len(name):]
    depth, start, parts, text = 0, None, [], ""
    for i, c in enumerate(inner):
        if c == "(":
            depth += 1
            if depth == 1:
                start = i + 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                text = inner[start:i]
                break
# the parameters, split at the commas outside brackets
    level, current = 0, ""
    for c in text:
        level += (c in "<({[") - (c in ">)}]")
        if c == "," and level == 0:
            parts.append(current)
            current = ""
        else:
            current += c
    parts.append(current)
    out = []
    for part in parts:
        part = part.split("=")[0].strip()
        m = re.match(r"^(.*?[\s&*>])(\w+)$", part)
        if m:
            out.append((m.group(1).strip(), m.group(2)))
    return out


def describe(type_):
    """A type as words for a docstring entry: `const Tensor &` is a Tensor."""
    t = re.sub(r"\b(const|static|inline|constexpr)\b|[&*]", "", type_).strip()
    return ("an " if t[:1] in "AEIOU" else "a ") + t if t else "the result"


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
