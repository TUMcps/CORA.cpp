"""header_sections - the fixed sections of a class header (#400): reading, checking and reordering

The header of a set class or a dynamics class has the same sections in the same order, each under a
marker line `    // Name ----...` (docs/CONTRIBUTING.md has the table). A declaration is in the section that the
source file of its definition implies (`basic.cpp`: Basic, `operators.cpp`: Operators, ...), and the
declarations of Operations and the sections below it are sorted by that file's name, so the header
reads like the folder listing of `src/<group>/<class>/`. This module reads a header into declarations,
says where each belongs and writes it in order; scripts/ci/layout.py calls it to check a header,
scripts/ci/sort_header_sections.py to rewrite one.

Syntax:
          issues = check_header(path, lines, defs=None)    the problems of one header, as messages
          text, notes = sort_header(path, text, defs=None)  the header in order, and what could not be placed
          defs = definitions(path, cls)                     {name: [(file stem, parameter types)]}
          issues = check_binding(path, lines)               the problems of a binding file (#453)

Inputs:
          path - the header, relative to the repository (include/cora/<group>/<class>/<class>.h)
          defs - the definitions of the class by function name, read from the folder src/<group>/<class>
                 when None (the tests give their own)

Outputs:
          the messages, each saying what to do; an empty list for a header in order

See also: scripts/ci/sort_header_sections.py, scripts/ci/layout.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.5
# Written:       01-December-2026
# Last update:   11-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import re
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layout  # noqa: E402


ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

# the headers that follow the rule: the set classes and the dynamics classes, one class per folder
TARGET = re.compile(r"^include/cora/(cont_set|cont_dynamics|hybrid_dynamics)/(\w+)/\2\.h$")


def is_target(path):
    """Whether a header (path relative to the repository) is under the rule."""
    return TARGET.match(path) is not None


# the sections in their order; Data is first, the nested types and constants stand ahead of Construction
SET_SECTIONS = ("Data", "Construction", "Basic", "Conversions", "Operators", "Operations")
DYNAMICS_SECTIONS = ("Data", "Construction", "Basic", "Operators", "Operations", "Simulation", "Reachability",
                     "Verification", "Conformance and identification")

# the sections that are sorted by the name of the source file (Conversions: conversions.cpp, then the rest)
SORTED = ("Conversions", "Operations", "Simulation", "Reachability", "Verification",
          "Conformance and identification")

# a dynamics operation goes to the first section whose pattern its file name matches, else to Operations
DYNAMICS_USES = (
    ("Simulation", r"^simulate"),
    ("Verification", r"^verify"),
    ("Conformance and identification", r"^(conform|isconform|identify|general_output_model)"),
    ("Reachability", r"^(reach|post|init_reach|one_step|output_set|canonical_form|trajectory_error|validate_step|"
                     r"expm_remainder|correction_matrix|error_solution|enclosure|hessian_enclosure|"
                     r"third_order_enclosure|linearize)|_solution"),
)

TYPES, TAIL, PROTECTED = "types", "tail", "protected"  # places that are no named section
MARKER_WIDTH = 100
KEYWORDS = ("if", "for", "while", "switch", "return", "sizeof", "static_assert", "decltype", "noexcept", "alignas")
CLASS_HEAD = (r"^class\s+(\w+)(?:\s+final)?\s*(?::\s*(?:public\s+|protected\s+|private\s+)?(?:virtual\s+)?([\w:]+))?"
              r"[^;]*$")  # the name and the base class
MARKER = re.compile(r"^\s*// (\S.*?) -{10,}\s*$")  # a section line (its name may hold commas)
OPERATOR = r"operator\s*(?:\(\)|\[\]|[^\s\w(]+)"


# ------------------------------------------------------------------------------------ the sources

def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8", newline="") as handle:
        return handle.read()


def balanced(text, start):
    """The text between the bracket that opens at text[start] and its partner."""
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] in "([{") - (text[i] in ")]}")
        if depth == 0:
            return text[start + 1:i]
    return text[start + 1:]


def signature(params):
    """The parameter types of a parameter list, without names, `const`, `&`, `*` and defaults: a tuple."""
    parts, depth, current = [], 0, ""
    for ch in params + ",":
        depth += (ch in "<([{") - (ch in ">)]}")
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    types = []
    for part in parts:
        part = re.sub(r"\s*=.*$", "", part.strip(), flags=re.S)
        if not part or part == "void":
            continue
        words = re.findall(r"[\w:]+|<|>|,", re.sub(r"\b(const|struct|class|typename)\b|[&*]", " ", part))
        if len(words) > 1 and re.match(r"\w+$", words[-1]) and words[-2] not in ("<", ","):
            words = words[:-1]
        types.append("".join(words))
    return tuple(types)


def definitions(path, cls):
    """{function name: [(file stem, parameter types)]} of the definitions `cls::name(...)` that stand at the
    top level of the .cpp files of the class folder (src/<group>/<class>/) and, for the conversions that
    another class holds (`src/cont_set/empty_set/polytope.cpp`), of the folders of the set classes."""
    group = os.path.dirname(path)[len("include/cora/"):]
    folders = ["src/" + group] + [f"src/cont_set/{x}" for x in sorted(set_names()) if f"cont_set/{x}" != group]
    found = {}

    # each folder, each .cpp file: the definitions at the top level of the file (brace depth 0)
    for folder in folders:
        if not os.path.isdir(os.path.join(ROOT, folder)):
            continue
        for name in sorted(os.listdir(os.path.join(ROOT, folder))):
            if not name.endswith(".cpp"):
                continue
            original = read(f"{folder}/{name}").split("\n")
            code = [c for c, _ in layout.scan(original, "cpp")]

            # the parameter list of a definition is read from the whole text, from its opening parenthesis
            full, depth, offset = "\n".join(code), 0, 0
            for line, text in zip(code, original, strict=True):
                if depth == 0:
                    for m in re.finditer(rf"\b{cls}::(~?\w+|{OPERATOR})\s*\(", line):
                        params = balanced(full, offset + m.end() - 1)
                        found.setdefault(re.sub(r"\s+", "", m.group(1)), []).append((name[:-4], signature(params)))
                if not text.startswith(("namespace", "} // namespace")):
                    depth += line.count("{") - line.count("}")
                offset += len(line) + 1
    return found


def set_names():
    """The folder names of the set classes (a file of that name holds a conversion to that class)."""
    root = os.path.join(ROOT, "src", "cont_set")
    return {x for x in os.listdir(root) if os.path.isdir(os.path.join(root, x))} if os.path.isdir(root) else set()


# ---------------------------------------------------------------------------------- declarations

class Chunk:
    """One declaration, with the comment lines above it and a comment beside it."""

    def __init__(self, lines, code):
        self.lines, self.code = lines, " ".join(" ".join(code).split())
        self.at = 0  # the line of the file where it starts
        self.kind = self.name = None  # data, types, friend, function, other; the function's name
        self.sig, self.inline = (), False
        self.section = self.stem = None
        self.note = None  # why it could not be placed


class Unit:
    """Chunks that stand together in the header (a doc comment and its overloads)."""

    def __init__(self, chunks, access, marker):
        self.chunks, self.access, self.marker = chunks, access, marker
        self.section, self.stem, self.index = None, "", 0

    def lines(self):
        return [x for chunk in self.chunks for x in chunk.lines]

    def code(self):
        return " ".join(chunk.code for chunk in self.chunks)


class Body:
    """A class body read: its units in the order of the header and the section lines it had."""

    def __init__(self, name, base, first, last):
        self.name, self.base, self.first, self.last = name, base, first, last  # the body is lines[first:last]
        self.units, self.markers = [], []  # a marker: (name, line, index of the next unit)


def strip_angles(text):
    out, depth = "", 0
    for ch in text:
        if ch == "<":
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
        elif not depth:
            out += ch
    return out


def open_paren(text):
    """The index of the first parenthesis outside template arguments."""
    depth = 0
    for i, ch in enumerate(text):
        depth += (ch == "<") - (ch == ">" and depth > 0)
        if ch == "(" and depth == 0:
            return i
    return -1


def classify(chunk):
    """Sets kind, name, signature and inline of a declaration from its code."""
    flat = " ".join(x for x in chunk.code.split(" ") if x)
    ops = []

    def mask(m):
        ops.append(re.sub(r"\s+", "", m.group(0)))
        return f"opr{len(ops) - 1}x"

    masked = re.sub(r"\[\[[^\]]*\]\]", " ", re.sub(OPERATOR, mask, flat))
    head = strip_angles(masked)
    using = re.match(r"^using\s+[\w:]+::(\w+)\s*;$", flat)
    if using:
        chunk.kind, chunk.name = "function", using.group(1)
        return
    if re.match(r"^friend\b", flat):
        chunk.kind = "friend"
        return
    if re.match(r"^(using|typedef|struct|class|enum|union)\b", flat) or \
            re.match(r"^template\s*<[^>]*>\s*(struct|class|using)\b", flat):
        chunk.kind = "types"
        return

    # a parenthesis before any `=` or `{` makes a function, else the declaration is data or a constant
    paren = head.find("(")
    equals = re.search(r"=(?!=)|\{", head)
    if paren < 0 or (equals and equals.start() < paren):
        chunk.kind = "types" if re.match(r"^(static|constexpr|inline)\b", flat) else "data"
        return
    m = re.search(r"(~?\w+)\s*$", head[:paren])
    name = m.group(1) if m else ""
    if name in KEYWORDS or not name:
        chunk.kind = "other"
        return
    if re.fullmatch(r"opr\d+x", name):
        name = ops[int(name[3:-1])]

    # the name is the identifier before the parenthesis; an operator was masked as oprNx
    chunk.kind, chunk.name = "function", name
    chunk.sig = signature(balanced(masked, open_paren(masked)))
    chunk.inline = bool(re.search(r"\)[^;{]*\{|= default|= delete", head))


def chunks_of(lines, code, indices):
    """The declarations of one block of lines: a declaration ends at a `;` or `}` outside brackets; the
    comment lines above it belong to it, those below the last one to the last one."""
    chunks, current, depth = [], [], 0
    for i in indices:
        current.append(i)
        text = code[i]
        depth += sum(text.count(c) for c in "{(") - sum(text.count(c) for c in "})")
        if depth == 0 and text.rstrip().endswith((";", "}")):
            chunks.append(current)
            current = []
    if current and chunks:
        chunks[-1] += current
    elif current:
        chunks.append(current)
    out = []
    for group in chunks:
        chunk = Chunk([lines[i] for i in group], [code[i] for i in group if code[i].strip()])
        chunk.at = group[0]
        classify(chunk)
        out.append(chunk)
    return out


def read_class(lines, code, name, base, first, last):
    """The units of the class body lines[first:last]."""
    body = Body(name, base, first, last)
    access, marker, depth, pp, block = "private", None, 0, 0, []

    def flush():
        nonlocal block
        if any(lines[i].strip() for i in block):
            # a preprocessor group is kept whole, anything else is cut into declarations
            if any(lines[i].lstrip().startswith("#") for i in block):  # a preprocessor group stays one declaration
                plain = [code[i] for i in block if not lines[i].lstrip().startswith("#")]
                chunk = Chunk([lines[i] for i in block], plain)
                chunk.at = block[0]
                classify(chunk)
                chunks = [chunk]
            else:
                chunks = chunks_of(lines, code, block)
            body.units.append(Unit(chunks, access, marker))
        block = []

    for i in range(first, last):
        line, text = lines[i], code[i]
        if depth == 0 and pp == 0:
            if re.match(r"^\s*(public|protected|private):\s*$", line):
                flush()
                access, marker = text.strip()[:-1], None
                continue

            # a section line is dropped: the sections are written anew
            if MARKER.match(line):
                flush()
                marker = MARKER.match(line).group(1)
                body.markers.append((marker, i, len(body.units)))
                continue
            if not line.strip():
                flush()
                continue
        if line.lstrip().startswith("#"):
            word = line.lstrip()[1:].lstrip()
            pp += word.startswith(("if", "ifdef", "ifndef")) - word.startswith("endif")
        depth += sum(text.count(c) for c in "{(") - sum(text.count(c) for c in "})")
        block.append(i)
    flush()
    return body


def merge_comments(body):
    """A unit that is a comment only belongs to the next one (the comment stands above it, after an empty line)."""
    out, carry = [], []
    for unit in body.units:
        if all(not chunk.code for chunk in unit.chunks):
            carry += unit.lines() + ([] if unit.lines()[-1].lstrip().startswith("///") else [""])
            continue
        if carry:
            unit.chunks[0].lines = carry + unit.chunks[0].lines
            carry = []
        out.append(unit)
    if carry and out:
        out[-1].chunks[-1].lines += [""] + carry
    body.units = out


def classes_of(lines, path):
    """The Bodies of the classes of a header that the rule covers: the one named as the folder."""
    code = [c for c, _ in layout.scan(lines, "cpp")]
    want = os.path.basename(path)[:-2].replace("_", "").lower()
    out = []
    for i, text in enumerate(code):
        m = re.match(CLASS_HEAD, text)
        if not m or m.group(1).lower() != want:
            continue
        start = i
        while "{" not in code[start]:
            start += 1
        end, depth = start, 0
        for end in range(start, len(code)):
            depth += code[end].count("{") - code[end].count("}")
            if depth == 0:
                break
        body = read_class(lines, code, m.group(1), m.group(2), start + 1, end)
        merge_comments(body)
        out.append(body)
    return out


# --------------------------------------------------------------------------------------- placing

def section_of(stem, name, cls, folder, kind, notes):
    """The section that the source file `stem` of a public function implies."""
    if stem == "basic":
        return "Basic"
    if stem == folder:
        return "Construction"
    if stem == "operators" or name.startswith("operator") and name != "operator=":
        return "Operators"
    if kind == "set":
        if stem == "conversions" or stem in set_names() or name == cls:
            return "Conversions"
        return "Operations"
    if name == cls or name == "~" + cls or name == "operator=":
        return "Construction"
    for section, pattern in DYNAMICS_USES:
        if re.search(pattern, stem):
            return section
    return "Operations"


def place(body, path, defs):
    """Section and source file of every unit (a unit whose chunks differ is split)."""
    kind = "set" if "/cont_set/" in path else "dyn"
    folder, cls = path.split("/")[-2], body.name
    defs = defs if defs is not None else definitions(path, cls)
    units, index = [], 0
    for unit in body.units:
        pieces = []
        for chunk in unit.chunks:
            section, stem = where(chunk, unit.access, cls, folder, kind, defs)
            if pieces and pieces[-1][0] == (section, stem):
                pieces[-1][1].append(chunk)
            else:
                pieces.append(((section, stem), [chunk]))
        for (section, stem), chunks in pieces:
            part = Unit(chunks, unit.access, unit.marker)
            part.section, part.stem, part.index = section, stem, index
            index += 1
            units.append(part)
    body.units = units


def where(chunk, access, cls, folder, kind, defs):
    """(section, source file stem) of one declaration."""
    # data members, types and friends have no source file; protected and private functions stay in the tail
    if chunk.kind == "data":
        return "Data", ""
    if chunk.kind == "types":
        return TYPES, ""
    if chunk.kind in ("friend", "other"):
        return TAIL, ""
    if access == "protected":
        return PROTECTED, ""
    if access == "private":
        return TAIL, ""

    # a public function: its definitions by name, the one with the signature of the declaration first
    name = chunk.name
    entries = defs.get(name, [])
    stems = [s for s, sig in entries if sig == chunk.sig] or [s for s, _ in entries]
    if len(set(stems)) > 1:
        chunk.note = f"{name}: defined in {', '.join(sorted(set(stems)))}"
        stems = [sorted(stems)[0]]
    if not stems:
        if chunk.inline:
            stems = ["operators" if name.startswith("operator") and name != "operator=" else
                     (folder if name in (cls, "~" + cls, "operator=") else "basic")]
        else:
            chunk.note = f"{name}: no definition in the class folder"
            stems = [re.sub(r"\W", "", name)]
    return section_of(stems[0], name, cls, folder, kind, chunk.note), stems[0]


def sort_key(unit):
    """The order of a unit inside its section: by the source file for the sorted sections."""
    if unit.section == "Conversions":
        return (unit.stem != "conversions", unit.stem if unit.stem != "conversions" else "", unit.index)
    if unit.section in SORTED:
        return (False, unit.stem, unit.index)
    return (False, "", unit.index)


# ------------------------------------------------------------------------------------- rendering

def marker_line(name):
    return ("    // " + name + " ").ljust(MARKER_WIDTH, "-")


def defined_names(code):
    """The names that a type or constant declaration defines."""
    names = set(re.findall(r"\b(?:struct|class|enum class|enum|union)\s+(\w+)", code))
    names |= set(re.findall(r"\busing\s+(\w+)\s*=", code))
    head = re.split(r"=(?!=)|\{|;", code, maxsplit=1)[0]
    if not re.match(r"^(struct|class|enum|union|using|typedef|template)\b", code):
        last = re.findall(r"(\w+)\s*$", head)
        names |= set(last)
    if code.startswith("typedef"):
        names |= set(re.findall(r"(\w+)\s*;", code))
    return names - {"static", "constexpr", "const", "inline"}


def split_members(unit):
    """The data members, one per line: `Tensor c_, G_;` becomes two lines (a member with a comment stays)."""
    out = []
    for chunk in unit.chunks:
        # a declaration of the form `Type a, b;` without a comment is split, anything else stays
        text = "\n".join(chunk.lines)
        m = re.match(r"^(\s*)([^\n/]*?);\s*$", text)
        if not m or "///" in text or "//" in text or "," not in m.group(2):
            out.append(chunk)
            continue

        # the declarators are cut at the commas outside brackets
        parts, depth, current = [], 0, ""
        for ch in m.group(2):
            depth += (ch in "<([{") - (ch in ">)]}")
            if ch == "," and depth == 0:
                parts.append(current)
                current = ""
            else:
                current += ch
        parts.append(current)

        # the type and the first name, then the names that follow (a pointer declarator is left alone)
        first = re.match(r"^(.*?)(\w+)((?:\s*=.*|\s*\{.*\})?)$", parts[0].strip())
        if not first or any(re.match(r"^\s*[*&]", p) for p in parts[1:]):
            out.append(chunk)
            continue
        base = first.group(1).rstrip()
        names = [first.group(2) + first.group(3)] + [p.strip() for p in parts[1:]]
        for one in names:
            sub = Chunk([f"{m.group(1)}{base} {one};"], [f"{base} {one};"])
            sub.kind, sub.section = "data", "Data"
            out.append(sub)
    unit.chunks = out


def render(body):
    """The new lines of the class body: pre-data types, Data, constants and types, the sections in order,
    the overrides, the rest (private members, friends) in the order of the header."""
    units = body.units

    # the units by place: data, nested types and constants, the tail
    data = [u for u in units if u.section == "Data"]
    types = [u for u in units if u.section == TYPES]
    refs = {}
    for u in types:
        refs[id(u)] = set().union(*(defined_names(c.code) for c in u.chunks))

    # the types and constants that a data member names (and those they name) stand ahead of the data
    pre, text = [], " ".join(u.code() for u in data)
    changed = True
    while changed:
        changed = False
        for u in types:
            if u not in pre and any(re.search(rf"\b{re.escape(n)}\b", text) for n in refs[id(u)] if n):
                pre.append(u)
                text += " " + u.code()
                changed = True

    # the function declarations name the types that stand in front
    functions = " ".join(u.code() for u in units if u.section not in ("Data", TYPES, TAIL, PROTECTED))

    # the rest of the types and constants stand after the data, ahead of Construction
    front = [u for u in types if u not in pre and (u.access == "public" or any(
        re.search(rf"\b{re.escape(n)}\b", functions) for n in refs[id(u)] if n))]
    tail = [u for u in units if u.section == TAIL or (u.section == TYPES and u not in pre and u not in front)]

    # the lines are written block by block, an access label before the first block of its access
    sections = SET_SECTIONS if body.set_kind else DYNAMICS_SECTIONS

    # `put` writes a block: an access label, a section line and the lines, with an empty line between blocks
    out, state = [], {"access": None, "tight": False}

    def put(lines, access=None, marker=None, tight=False):
        if access and access != state["access"]:
            if out:
                out.append("")
            out.append(f"  {access}:")
            state["access"] = access
            state["tight"] = True
        if marker:
            # two empty lines above a section line (none right below an access label), one below it
            if out and not state["tight"]:
                out.extend(["", ""])
            out.extend([marker_line(marker), ""])
            state["tight"] = True
        if lines:
            if out and not (state["tight"] or tight):
                out.append("")
            out.extend(lines)
            state["tight"] = False

    # the types of the data first, the data in one tight block, then the sections in their order
    for u in pre:
        put(u.lines(), u.access)
    if data:
        put([], data[0].access, "Data")
        for k, u in enumerate(data):
            split_members(u)
            put(u.lines(), u.access, tight=k > 0)
        state["tight"] = False
    for u in front:
        put(u.lines(), u.access)
    for section in sections[1:]:
        members = sorted((u for u in units if u.section == section), key=sort_key)
        if members:
            put([], "public", section)
            for u in members:
                put(u.lines(), "public")

    # the overrides, then the private members, friends and helpers as the header had them
    protected = [u for u in units if u.section == PROTECTED]
    if protected:
        put([], "protected", f"Implementation of {body.base}" if body.base else "Protected")
        for u in protected:
            put(u.lines(), "protected")
    # the private members, friends and helpers stand under their own section line
    private = next((u for u in tail if u.access == "private"), None)
    for u in tail:
        if u is private:
            put([], "private", "Private")
        put(u.lines(), u.access)
    return out


def prepare(lines, path, defs=None):
    """The covered classes of a header, with every unit placed."""
    bodies = classes_of(lines, path)
    for body in bodies:
        body.set_kind = "/cont_set/" in path
        place(body, path, defs)
    return bodies


def sort_header(path, text, defs=None):
    """The header text with the body of every covered class in order, and the notes on what could not be placed."""
    lines = text.split("\n")
    bodies = prepare(lines, path, defs)
    notes = []
    for body in reversed(bodies):
        notes += [f"{path}: {body.name}: {c.note}" for u in body.units for c in u.chunks if c.note]
        lines[body.first:body.last] = render(body)
    return "\n".join(lines), notes


# --------------------------------------------------------------------------------------- checking

# a free operator function, at the start of a line
FREE_OPERATOR = re.compile(r"^(?:inline\s+)?[\w:<>&*][\w:<>&* ]*\s+operator\W")
OPERATORS_LINE = re.compile(r"^// Operators -{10,}$")


def check_free_operators(lines):
    """The free operator functions after the classes stand under a divider `// Operators ---` at the margin."""
    first = next((i for i, line in enumerate(lines) if FREE_OPERATOR.match(line)), None)
    if first is not None and not any(OPERATORS_LINE.match(line) for line in lines[:first]):
        return [f"line {first + 1}: the operator functions after the class stand under a divider at the margin: "
                "'// Operators ' and dashes to column 100"]
    return []


def check_header(path, lines, defs=None):
    """The problems of a header: the sections in order, data first with a comment each, every declaration
    under the section its source file implies, the sorted sections sorted."""
    issues = check_free_operators(lines)

    # one class after the other: the section lines, then every unit in the order of the header
    for body in prepare(lines, path, defs):
        sections = SET_SECTIONS if body.set_kind else DYNAMICS_SECTIONS

        # a section line must be a known one and in order
        names = body.name + ": "
        last = -1
        for marker, line, _ in body.markers:
            known = marker in sections or marker.startswith("Implementation of ") or marker in ("Protected", "Private")
            if not known:
                issues.append(f"line {line + 1}: {names}the section '{marker}' is none of "
                              f"{', '.join(sections[:1] + sections[1:])}: use these sections (docs/CONTRIBUTING.md)")
            elif marker in sections:
                if sections.index(marker) < last:
                    issues.append(f"line {line + 1}: {names}the section '{marker}' stands after "
                                  f"'{sections[last]}'; the order is {', '.join(sections)}")
                last = max(last, sections.index(marker))

        # the data members must come before the first function; the sorted sections follow their file names
        seen_function, seen_private, last_stem = False, False, {}
        for unit in body.units:
            at = unit.chunks[0].at + 1
            if unit.section == "Data":
                if seen_function:
                    issues.append(f"line {at}: {names}a data member after a function: the data members come "
                                  "first, in the section 'Data'")
                for chunk in unit.chunks:
                    if "///<" not in "\n".join(chunk.lines):
                        issues.append(f"line {chunk.at + 1}: {names}a data member without a comment "
                                      "`///< what it holds`")
                    if re.match(r"^[^=({]*\w\s*,", chunk.code.split(";")[0]) and "<" not in chunk.code.split(",")[0]:
                        issues.append(f"line {chunk.at + 1}: {names}one data member per line")
                if unit.marker != "Data":
                    issues.append(f"line {at}: {names}a data member outside the section 'Data'")
                continue

            # types and the tail carry no section line; the rest stands under its own and is sorted
            if unit.section in (TYPES, TAIL):
                if unit.section == TAIL and unit.marker not in (None, "Private"):
                    issues.append(f"line {at}: {names}a private member or a friend under the section "
                                  f"'{unit.marker}': they stand last, after the overrides")
                elif unit.section == TAIL and unit.access == "private" and not seen_private:
                    if unit.marker != "Private":
                        issues.append(f"line {at}: {names}the private members stand under the section line "
                                      "'// Private ---'")
                    seen_private = True
                continue
            seen_function = True

            # the section a declaration belongs to is the one its source file implies
            wanted = unit.section if unit.section != PROTECTED else None
            if unit.section == PROTECTED:
                if not (unit.marker or "").startswith(("Implementation of", "Protected")):
                    issues.append(f"line {at}: {names}a protected member needs the section "
                                  "'Implementation of <base>' above it")
                continue
            if unit.marker != wanted:
                note = next((c.note for c in unit.chunks if c.note), "")
                issues.append(f"line {at}: {names}{unit.chunks[0].name} belongs to the section '{wanted}' "
                              f"(its file is {unit.stem}.cpp), it stands under '{unit.marker}'" +
                              (f" ({note})" if note else ""))
                continue
            if unit.section in SORTED:
                key = sort_key(unit)[:2]
                if unit.section in last_stem and key < last_stem[unit.section][0]:
                    issues.append(f"line {at}: {names}{unit.chunks[0].name} ({unit.stem}.cpp) stands after "
                                  f"{last_stem[unit.section][1]}.cpp: sort '{unit.section}' by the file name")
                last_stem[unit.section] = (key, unit.stem)
    return issues


# ---------------------------------------------------------------------------------------- bindings

# The binding of a class has the sections of its header, every binder only its dividers as comments (#453)
BINDING = re.compile(r"^src/global/python/bindings/bind_(\w+)\.cpp$")

# the binding files of src/nn, converted by their own task: the list may only shrink
BINDINGS_UNCONVERTED = ("neural_network", "rl", "train", "verify")

BINDER = re.compile(r"^[\w:<>, ]+ bind_\w+\(py::module_ &\w*(?:, [^)]*)?\) \{$")
DIVIDER_LINE = re.compile(r"^    // ([A-Z][A-Za-z ]+?) -{10,}$")
CLASS_DECL = re.compile(r"> cls\(")
ENTRY = re.compile(r"\.def\w*\(\s*(?:\"(\w+)\"|py::init)")

# the operators of Python name the operation of the header that they call
DUNDERS = {"__eq__": "isequal", "__ne__": "isequal", "__add__": "plus", "__radd__": "plus", "__sub__": "minus",
           "__rsub__": "minus", "__mul__": "times", "__rmul__": "times", "__neg__": "uminus",
           "__truediv__": "rdivide", "__le__": "less_equal", "__lt__": "less", "__pow__": "power"}


def is_binding(path):
    """Whether a path is a binding file of the rule (the nn bindings are not yet)."""
    m = BINDING.match(path)
    return bool(m) and m.group(1) not in BINDINGS_UNCONVERTED


def header_of(name):
    """The header of the class that bind_<name>.cpp binds, or None."""
    for group in ("cont_set", "cont_dynamics", "hybrid_dynamics"):
        path = f"include/cora/{group}/{name}/{name}.h"
        if os.path.isfile(os.path.join(ROOT, path)) and is_target(path):
            return path
    return None


def declared_sections(path, lines=None, defs=None):
    """({function name: {sections}}, the sections of the class, its name) of a header: where each function stands."""
    lines = lines if lines is not None else read(path).split("\n")
    bodies = prepare(lines, path, defs)
    if not bodies:
        return {}, (), ""
    body = bodies[0]
    sections = SET_SECTIONS if body.set_kind else DYNAMICS_SECTIONS
    found = {}
    for unit in body.units:
        if unit.section in sections[1:]:
            for chunk in unit.chunks:
                if chunk.kind == "function":
                    found.setdefault(chunk.name, set()).add(unit.section)
    found.setdefault(body.name, {"Construction"})
    return found, sections[1:], body.name


def balanced_end(text, start):
    """The index of the bracket that closes the one at text[start], in text without strings and comments."""
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] in "([{") - (text[i] in ")]}")
        if depth == 0:
            return i
    return len(text) - 1


def statements(code):
    """The statements of a block of code lines: [text] cut at the semicolons outside brackets."""
    out, depth, current = [], 0, ""
    for ch in code:
        current += ch
        depth += (ch in "([{") - (ch in ")]}")
        if ch == ";" and depth == 0:
            out.append(current.strip())
            current = ""
    if current.strip():
        out.append(current.strip())
    return out


def binder_spans(lines):
    """[(first body line, last body line)] of the binders of a file (0-based, the closing brace excluded)."""
    spans = []
    for i, line in enumerate(lines):
        if BINDER.match(line):
            end = next((j for j in range(i + 1, len(lines)) if lines[j] == "}"), len(lines))
            spans.append((i + 1, end))
    return spans


def check_binding(path, lines, declared=None):
    """The problems of a binding file: no comment but the dividers and no lambda of several lines in a binder; for a
    class, the sections of its header in order, one statement `cls.def(...)` under each, each name under the section
    of its declaration. `declared` is what declared_sections gives for the header, read when None."""
    if not is_binding(path):
        return []
    issues = []
    scanned = layout.scan(lines, "cpp")
    code = [c for c, _ in scanned]

    # a helper is named by what it does: a constructor by its input (`aux_from_arrays`), never `aux_new` or `..._2`
    for i, line in enumerate(code):
        m = re.match(r"^[\w:<>,&* ]+? (aux_\w+)\(", line)
        if m and (m.group(1) == "aux_new" or re.search(r"_\d+$", m.group(1)) or m.group(1).endswith("_new")):
            issues.append(f"line {i + 1}: the helper {m.group(1)} is named by its input (`aux_from_arrays`), not "
                          "`new` or a number: name the difference between overloads")
    for first, last in binder_spans(lines):
        # a comment is none of the binder's: the docstrings carry the meaning
        for i in range(first, last):
            text, kind = scanned[i]
            if kind and not DIVIDER_LINE.match(lines[i]):
                issues.append(f"line {i + 1}: a comment in a binder: the sections are its only comments (#453)")

        # a lambda of several lines becomes an `aux_<what>` helper of the AUXILIARY section
        block = "\n".join(code[first:last])
        for m in re.finditer(r"\[\]\s*\(", block):
            brace = block.find("{", balanced_end(block, m.end() - 1))
            if "\n" in block[m.start():balanced_end(block, brace) + 1]:
                issues.append(f"line {first + block.count(chr(10), 0, m.start()) + 1}: a lambda of several lines in "
                              "a binder: make it a named `aux_<what>` in the AUXILIARY section (#453)")
        issues += check_class_sections(lines, code, first, last, path, declared)
    return issues


def check_class_sections(lines, code, first, last, path, declared):
    """The sections of the class that a binder declares as `cls`."""
    decl = next((i for i in range(first, last) if CLASS_DECL.search(code[i])), None)
    name = BINDING.match(path).group(1)
    header = header_of(name)
    if decl is None or (header is None and declared is None):
        return []
    functions, sections, cls = declared if declared is not None else declared_sections(header)
    issues, seen = [], -1
    marks = [i for i in range(decl, last) if DIVIDER_LINE.match(lines[i])]
    for k, i in enumerate(marks):
        section = DIVIDER_LINE.match(lines[i]).group(1)
        end = marks[k + 1] if k + 1 < len(marks) else last
        if section not in sections:
            issues.append(f"line {i + 1}: the section '{section}' is none of {', '.join(sections)}: a binding has "
                          "the sections of its header (#453)")
            continue
        if sections.index(section) <= seen:
            issues.append(f"line {i + 1}: the section '{section}' stands after '{sections[seen]}': the order is "
                          f"{', '.join(sections)}")
        seen = max(seen, sections.index(section))

        # one statement under the divider, the chain of cls
        text = [x for x in statements("\n".join(code[i + 1:end]))]
        if len(text) != 1 or not text[0].startswith("cls."):
            issues.append(f"line {i + 1}: the section '{section}' holds {len(text)} statements: one `cls.def(...)` "
                          "chain per section")
            continue

        # each name under the section of its declaration
        raw = "\n".join(lines[i + 1:end])
        entries = list(ENTRY.finditer(raw))
        for n, m in enumerate(entries):
            py_name = m.group(1) or "__init__"
            call_text = raw[m.start():entries[n + 1].start() if n + 1 < len(entries) else len(raw)]
            line_no = i + 2 + raw.count("\n", 0, m.start())
            call = functions.get(name_of(py_name, call_text, functions, cls))
            if call and section not in call:
                issues.append(f"line {line_no}: {py_name} is declared under {', '.join(sorted(call))} in the header, "
                              f"it stands under '{section}'")
    return issues


def name_of(py_name, text, functions, cls):
    """The name of the header function that a binding calls: its own, the `&Class::name` it names, the operator's."""
    if py_name == "__init__":
        return cls
    if py_name in functions:
        return py_name
    pointer = re.search(r"&\w+::(\w+)", text)
    if pointer and pointer.group(1) in functions:
        return pointer.group(1)
    return DUNDERS.get(py_name, py_name)


# ----------------------------------------  END OF CODE  ----------------------------------------- #
