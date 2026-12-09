"""input_checks_helpers - the input checks of every function move into `aux_check_` helpers (#394)

Every guarded function ends up as

    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(<args>);

    // its steps

The checks of a function (CORA_CHECK, `if (checks.on()) ...`, the tolerance check of resolve_tol) move
into a free helper of the AUXILIARY section that raises with `if (!(cond)) CORA_FAIL(...)`. The helper
takes what the checks read as arguments: parameters, locals above them, `*this` as `self`, private
members by value. A check that needs an intermediate result gets a helper of its own, called where
the intermediate exists. libclang gives the declarations; the identifiers of a check are found in its
text. What it cannot move safely (an early return, a private member of another object, a local that
cannot be named) is left for a hand edit: layout.py names it.

Syntax:
          python3 scripts/ci/input_checks_helpers.py --build-dir DIR [--dry] [PATH ...]

Inputs:
          DIR - a build directory with compile_commands.json
          PATH - the folders or files (default src); needs `pip install libclang`

Outputs:
          the numbers of functions moved, left, and helpers written

See also: scripts/ci/input_checks_rename.py, scripts/ci/input_checks_raise.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   08-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import json
import os
import re
import shlex
import subprocess

import clang.cindex as ci
import layout
from input_checks_raise import depth_end


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GUARD = re.compile(r"^(\s*)(?:const )?(?:cora::)?(?:detail::)?(InputChecks|Validation) checks;( // ---)?$")
END = "// end of input checks ---"
IDENT = re.compile(r"[A-Za-z_]\w*")
ARITHMETIC = {ci.TypeKind.BOOL, ci.TypeKind.INT, ci.TypeKind.UINT, ci.TypeKind.LONG, ci.TypeKind.ULONG,
              ci.TypeKind.LONGLONG, ci.TypeKind.ULONGLONG, ci.TypeKind.DOUBLE, ci.TypeKind.FLOAT,
              ci.TypeKind.CHAR_S, ci.TypeKind.UCHAR, ci.TypeKind.SHORT, ci.TypeKind.USHORT, ci.TypeKind.ENUM}


class Hand(Exception):
    """A function that the script leaves for a hand edit; the message says why."""


# ------------------------------------------  the text  ------------------------------------------ #

def split3(text):
    """The first two top-level commas split text in three."""
    parts, depth, last = [], 0, 0
    for k, c in enumerate(text):
        depth += c in "([{"
        depth -= c in ")]}"
        if c == "," and depth == 0 and len(parts) < 2:
            parts.append(text[last:k])
            last = k + 1
    return parts + [text[last:]]


def fail_call(cond, ident, message):
    """`if (!(cond)) CORA_FAIL(id, text)` for a CORA_CHECK; the message is a callable."""
    lam = re.match(r"\s*\[[&=]?\]\s*\{\s*return\s*(.*?);\s*\}\s*$", message, re.S)
    text = lam.group(1) if lam else f"({message.strip()})()"
    return f"if (!({cond.strip()})) CORA_FAIL({ident.strip()}, {text});"


def convert_checks(text):
    """The CORA_CHECKs of a text as `if (!(cond)) CORA_FAIL(...)`, `if (checks.on())` without its guard."""
    code = "\n".join(x[0] for x in layout.scan(text.split("\n"), "cpp"))  # strings blanked, same offsets
    out, k = [], 0
    for m in re.finditer(r"\bCORA_CHECK\(", code):
        if m.start() < k:
            continue
        end = depth_end(code, m.end() - 1, "(", ")")
        cond, ident, message = (text[a:b] for a, b in spans(code, m.end(), end - 1))
        out.append(text[k:m.start()])
        out.append(fail_call(cond, ident, message))
        k = end + 1 if text[end:end + 1] == ";" else end
    out.append(text[k:])
    text = "".join(out)
    # `if (checks.on()) CALL;` and `if (checks.on()) { ... }`: the helper only runs with the checks on
    text = re.sub(r"if \(checks\.on\(\)\)\s*\{\n(.*?)\n\s*\}(?=\n|$)", lambda m: m.group(1), text, flags=re.S)
    text = re.sub(r"if \(checks\.on\(\)\)\s*", "", text)
    return text


def spans(code, start, end):
    """The spans of the first three arguments between start and end of a call (the third runs to the end)."""
    cuts, depth = [start - 1], 0
    for k in range(start, end):
        depth += code[k] in "([{"
        depth -= code[k] in ")]}"
        if code[k] == "," and depth == 0 and len(cuts) < 3:
            cuts.append(k)
    cuts.append(end)
    return [(cuts[i] + 1, cuts[i + 1]) for i in range(3)]


def tolerance(text):
    """(text for main, text for the helper) of a unit that resolves a tolerance with the checks."""
    m = re.search(r"resolve_tol\(checks,\s*", text)
    if not m:
        return text, None
    end = depth_end(text, m.start() + len("resolve_tol"), "(", ")")
    args = [a.strip() for a in split_all(text[m.end():end - 1])]
    if len(args) == 3:
        tol, dtype, op = args
        main, check = f"resolve_tol({tol}, {dtype})", f"check_tol({tol}, {dtype}, {op})"
    else:
        tol, op = args
        main, check = f"resolve_tol({tol})", f"check_tol({tol}, {op})"
    unit = text[:m.start()] + main + text[end:]
    if re.match(r"\s*(?:static_cast<void>\()?resolve_tol", text):
        unit = ""  # a statement of its own: nothing is left for the main function
    return unit, check + ";"


def split_all(text):
    parts, depth, last = [], 0, 0
    for k, c in enumerate(text):
        depth += c in "([{"
        depth -= c in ")]}"
        if c == "," and depth == 0:
            parts.append(text[last:k])
            last = k + 1
    return parts + [text[last:]]


# ---------------------------------------  the declarations  ------------------------------------- #

def nested_names(cls):
    """The names of the types declared inside a class and its bases."""
    kinds = (ci.CursorKind.STRUCT_DECL, ci.CursorKind.CLASS_DECL, ci.CursorKind.ENUM_DECL,
             ci.CursorKind.TYPEDEF_DECL, ci.CursorKind.TYPE_ALIAS_DECL)
    names = {}
    for c in cls.get_children():
        if c.kind in kinds:
            names[c.spelling] = cls.spelling
        elif c.kind == ci.CursorKind.CXX_BASE_SPECIFIER:
            for k, v in nested_names(c.type.get_declaration()).items():
                names.setdefault(k, v)
    return names


def type_of(cursor, scope=None):
    """The spelling of a declared type for a parameter list: scalars by value, the rest by const reference."""
    t = cursor.type
    spelling = t.spelling.replace("cora::", "")
    canonical = t.get_canonical()
    inner = canonical.get_pointee() if canonical.kind in (ci.TypeKind.LVALUEREFERENCE, ci.TypeKind.RVALUEREFERENCE) \
        else canonical
    if "lambda" in spelling or "(unnamed" in spelling or "anonymous" in spelling:
        raise Hand(f"the type of {cursor.spelling} cannot be named")
    base = re.sub(r"\s*&&?$", "", spelling).strip()
    if inner.kind != ci.TypeKind.POINTER:  # the const of a pointer belongs to its pointee
        base = re.sub(r"^const\s+", "", base)
    elif scope is None and "::" not in base:
        base = inner.spelling.replace("cora::", "")
    if scope is None and inner.kind == ci.TypeKind.RECORD and "::" not in base:
        base = re.sub(r"^const\s+", "", inner.spelling.replace("cora::", ""))  # a nested type, named in full
    for name, owner in (nested_names(scope) if scope is not None else {}).items():
        base = re.sub(rf"(?<![\w:]){name}\b", f"{owner}::{name}", base)
    if inner.kind in ARITHMETIC or inner.kind == ci.TypeKind.POINTER:
        return base
    if t.kind == ci.TypeKind.LVALUEREFERENCE and not canonical.get_pointee().is_const_qualified():
        return base + " &"
    return f"const {base} &"


def class_members(cls, seen=None):
    """name -> (kind, access, static, type cursor) for the fields and methods of a class and its bases."""
    out = {}
    seen = seen or set()
    if cls is None or cls.hash in seen:
        return out
    seen.add(cls.hash)
    for c in cls.get_children():
        if c.kind == ci.CursorKind.CXX_BASE_SPECIFIER:
            base = c.type.get_declaration()
            for k, v in class_members(base, seen).items():
                if v[1] != "PRIVATE":
                    out.setdefault(k, v)
        elif c.kind == ci.CursorKind.FIELD_DECL:
            out[c.spelling] = ("field", c.access_specifier.name, False, c)
        elif c.kind == ci.CursorKind.CXX_METHOD:
            out.setdefault(c.spelling, ("method", c.access_specifier.name, c.is_static_method(), c))
    return out


# -------------------------------------------  one file  ------------------------------------------ #

def compile_args(path, commands):
    entry = commands[path]
    args, skip = [], False
    for a in shlex.split(entry["command"])[1:]:
        if skip:
            skip = False
        elif a in ("-o", "-MT", "-MF"):
            skip = True
        elif a not in ("-MD", "-c") and not a.endswith(".cpp"):
            args.append(a)
    return args + ["-isystem", "/usr/lib/gcc/x86_64-linux-gnu/12/include", "-fsyntax-only",
                   "-Wno-unknown-warning-option"]


def functions_of(tu, path):
    """The function definitions of the file: (cursor, first line, last line), 1-based."""
    out = []
    kinds = (ci.CursorKind.FUNCTION_DECL, ci.CursorKind.CXX_METHOD, ci.CursorKind.CONSTRUCTOR,
             ci.CursorKind.FUNCTION_TEMPLATE)
    for c in tu.cursor.walk_preorder():
        if c.kind in kinds and c.is_definition() and c.location.file and c.location.file.name == path:
            out.append((c, c.extent.start.line, c.extent.end.line))
    return out


def declared_names(cursor, first, last, path):
    """name -> line for the locals and parameters declared in the lines first..last."""
    found = {}
    for c in cursor.walk_preorder():
        if c.kind in (ci.CursorKind.VAR_DECL, ci.CursorKind.PARM_DECL) and c.location.file \
                and c.location.file.name == path and first <= c.location.line <= last:
            found[c.spelling] = c.location.line
    return found


def names_in(text):
    """The identifiers of a text (strings and comments blanked by the caller) that are no member of
    another object or a qualified name."""
    out = []
    for m in IDENT.finditer(text):
        before = text[max(0, m.start() - 2):m.start()].rstrip(" ")
        if before.endswith((".", "->", "::")):
            continue
        out.append((m.group(0), m.start(), m.end()))
    return out


def blank(lines, a, b):
    """The code of lines a..b with strings and comments blanked."""
    code = layout.scan(lines, "cpp")
    return "\n".join(code[k][0] for k in range(a, b + 1))


def declared_in(lines, a, b):
    """The names that a declaration unit declares (its first declarator and those after a comma)."""
    code = blank(lines, a, b).split(";")[0]
    return re.findall(r"(?:^|,)\s*(?:[\w:<>&*]+\s+)*?(\w+)\s*(?:=|\{|\()", code, re.M)[:4]


def unit_kind(lines, a, b, first, later):
    """'check', 'tol' (a tolerance declaration), 'decl' (a local only the checks read), or 'other'."""
    code = re.sub(r"\{\s*return[^;]*;\s*\}", "{}", blank(lines, a, b))
    has_check = re.search(r"\bCORA_CHECK\b|\bchecks\.on\(\)|\bresolve_tol\(checks", code)
    if re.search(r"\breturn\b|hand_over", code):
        return "mixed" if has_check else "other"
    rest = re.sub(r"\bchecks\.on\(\)|\bresolve_tol\(checks", "", code)
    if re.search(r"\bchecks\b", rest):
        return "mixed"
    if re.search(r"\bvalidate_\w+\(|\.validate\(\)", code) and not re.search(r"\bCORA_CHECK\b", code):
        return "other"  # a private member check or a validate() of options: it guards itself
    if re.search(r"\bresolve_tol\(checks", code) and not re.search(r"\bCORA_CHECK\b|\bchecks\.on\(\)", code):
        return "tol"
    if re.search(r"\bCORA_CHECK\b|\bchecks\.on\(\)|\bresolve_tol\(checks", code):
        return "check"
    decl = re.match(r"(?:const\s+)?(?:auto|[\w:<>,]+(?:\s*[&*])?)\s+(\w+)\s*(?:=|\{|\()", first)
    if decl and code.rstrip().endswith(";"):
        names = re.findall(r"\b(\w+)\s*(?:=|\{|\()", code.split(";")[0])
        if not any(re.search(rf"\b{n}\b", later) for n in names[:1]):
            return "decl"
    return "other"


def transform(lines, g, e, func, path, taken):
    """The lines that replace the guard (index g) to the marker (index e) of a function, and the
    helper's lines or None; raises Hand."""
    indent = " " * (len(lines[g]) - len(lines[g].lstrip()))
    units = layout.units(lines, g + 1, e, len(indent))
    last = func.extent.end.line
    later = blank(lines, e + 1, last - 1)
    kinds = [unit_kind(lines, a, b, first, later) for a, b, first in units]
    # a local that a step of the main function reads is no local of the checks
    after = later
    for k in range(len(units) - 1, -1, -1):
        a, b, first = units[k]
        if kinds[k] == "decl" and any(re.search(rf"\b{n}\b", after) for n in declared_in(lines, a, b)):
            kinds[k] = "other"
        if kinds[k] == "other":
            after += "\n" + blank(lines, a, b)
    if "mixed" in kinds:
        a, b, first = units[kinds.index("mixed")]
        raise Hand(f"a check with a return or other use of checks: {first.strip()[:50]}")
    kind_name = GUARD.match(lines[g]).group(2)
    guard = [indent + "// check inputs", indent + f"{kind_name} checks;"]
    out, cur, tails, calls = list(guard), [], [], 0

    def flush():
        """The run of checks collected so far becomes a helper call, then the main parts of its units."""
        nonlocal cur, tails, calls
        if any(k in ("check", "tol") for _, k, _, _ in cur):
            runs = [t for t, _, _, _ in cur]
            # a lone call that already checks stays as it is
            if len(cur) == 1 and cur[0][1] == "check" and re.fullmatch(
                    r"\s*if \(checks\.on\(\)\) (?:\w+::)?(?:aux|priv)_check\w*\([^;]*\);", cur[0][0], re.S):
                call = cur[0][0].strip()
                helper = None
            else:
                helper, call = build_helper(lines, cur[0][2], cur[-1][3], func, path, runs, taken, calls)
                call = indent + call
                if helper:
                    helpers.extend(helper)
            # the call under what stands above it, then the main parts of the run's units
            if len(out) > len(guard):
                out.append("")
            out.append(call if call.startswith(indent) else indent + call.strip())
            calls += 1
            if tails:
                out.append("")
                out.extend(tails)
        cur, tails = [], []

    helpers = []
    for (a, b, _), kind in zip(units, kinds, strict=True):
        text = "\n".join(lines[a:b + 1])
        if kind == "tol":
            main, check = tolerance(text)
            cur.append((check, "tol", a, b))
            if main:
                nm = re.match(r"\s*(?:const\s+)?(?:[\w:<>]+\s+)?(\w+)\s*=", main)
                name = nm.group(1) if nm else None
                ahead = "\n".join(blank(lines, x, y) for (x, y, _), k2 in zip(units, kinds, strict=True)
                                   if x > a and k2 != "other")
                if name and re.search(rf"\b{name}\b", ahead):  # a later check reads it: the helper resolves it too
                    if not re.match(r"\s*(?:const\s+)?\w+\s+\w+\s*=", main):
                        raise Hand(f"a check reads the tolerance {name} that is assigned")
                    cur.append((main.strip(), "decl", a, b))
                tails.append(main if main.startswith(indent) else indent + main)
        elif kind in ("check", "decl"):
            cur.append((text, kind, a, b))
        else:
            flush()
            if out[-1].strip() != "" and (lines[a - 1].strip() == "" or (
                    len(out) <= len(guard) and not lines[a].lstrip().startswith("if (checks.on())")) or
                                          out[-1].lstrip().startswith("if (checks.on())")):
                out.append("")
            out.extend(lines[a:b + 1])
    flush()
    return out, helpers


def build_helper(lines, first, last, func, path, runs, taken, index):
    """(helper lines, call line) of a run of checks."""
    # the class of the function, and the locals above the checks
    cls = func.semantic_parent if func.kind in (ci.CursorKind.CXX_METHOD, ci.CursorKind.CONSTRUCTOR) else None
    members = class_members(cls) if cls is not None else {}
    static = func.kind == ci.CursorKind.CXX_METHOD and func.is_static_method()
    first_line = first + 1
    inner = declared_names(func, first_line, last + 1, path)
    params = {a.spelling: a for a in func.get_arguments()}
    outer = {}
    for c in func.walk_preorder():
        if c.kind == ci.CursorKind.VAR_DECL and c.location.file and c.location.file.name == path \
                and c.location.line < first_line and c.spelling != "checks":
            outer[c.spelling] = c
    # the text of the helper, and the names its checks use
    body = convert_checks("\n".join(runs))
    code = re.sub(r"\bsizeof\b", "", layout.scan(body.split("\n"), "cpp") and
                  "\n".join(x[0] for x in layout.scan(body.split("\n"), "cpp")))
    args, signature, rewrites, used = [], [], [], set()
    uses_self = False
    for name, _, _end in names_in(code):
        if name in used or name in inner or name in ("checks", "this"):
            continue
        if name in params or name in outer:
            used.add(name)
            c = params.get(name) or outer[name]
            args.append(name)
            kind_c = type_of(c, cls)
            signature.append(f"{kind_c}{'' if kind_c.endswith('&') else ' '}{name}".replace("& ", "&"))
            continue
        # a member of the class: a method or a field
        member = members.get(name)
        if member is None:
            continue
        kind, access, is_static, decl = member
        if kind == "method":
            if access != "PUBLIC":
                calls = re.findall(rf"(?<![\w.>:]){name}\(([^)]*)\)", code)
                if not calls or any(c.strip() for c in calls):
                    raise Hand(f"the private method {name}")
                if name not in used:  # its value, as an argument
                    used.add(name)
                    args.append(f"{name}()")
                    t = decl.result_type
                    spelling = re.sub(r"^const\s+|\s*&$", "", t.spelling.replace("cora::", ""))
                    scalar = t.get_canonical().kind in ARITHMETIC
                    signature.append(f"{spelling} {name}" if scalar else f"const {spelling} &{name}")
                    rewrites.append((name + "()", name))
                continue
            uses_self = True
        elif static or cls is None:
            continue
        else:
            used.add(name)
            taken_names = {*params, *outer, *inner}
            pname = name.rstrip("_") if name.endswith("_") and name.rstrip("_") not in taken_names else name
            rewrites.append((name, pname))
            args.append(name)
            kind_d = type_of(decl, cls)
            signature.append(f"{kind_d}{'' if kind_d.endswith('&') else ' '}{pname}".replace("& ", "&"))
    # the checks only read what they are given
    for name in args:
        bare = name.rstrip("()")
        if re.search(rf"\b{bare}\b(?:\[[^\]]*\])*\s*(?:=(?!=)|\+=|-=|\*=|\+\+|--)|\b{bare}\.(?:push_back|emplace_back|"
                     rf"insert|erase|assign|resize|clear)\b|(?:\+\+|--)\s*{bare}\b", code):
            raise Hand(f"the checks change {bare}")
    if any("__" in x or "(unnamed" in x for x in signature):
        raise Hand("a type that cannot be named")
    # a private member of another object cannot be read by the helper
    for name, start, _ in [(m.group(0), m.start(), m.end()) for m in IDENT.finditer(code)]:
        before = code[max(0, start - 2):start].rstrip(" ")
        if before.endswith((".", "->")) and name in members and members[name][0] == "field" \
                and members[name][1] != "PUBLIC":
            raise Hand(f"the private member {name} of another object")
    # the names of the members as the helper's parameters, the methods through `self`
    for old, new in rewrites:
        if old.endswith("()"):
            body = re.sub(rf"(?<![\w.>:]){re.escape(old)}", new, body)
        elif old != new:
            body = re.sub(rf"(?<![\w.>:])\b{old}\b(?!\s*\()", new, body)
    if cls is not None:
        for name, (kind, _, is_static, _) in members.items():
            if kind == "method":
                qual = f"{cls.spelling}::" if (static or is_static) else "self."
                body = re.sub(rf"(?<![\w.>:]){name}\(", f"{qual}{name}(", body)
        body = re.sub(r"\*this\b", "self", body)
        body = re.sub(r"\bthis->", "self.", body)
        # not in a string literal or a comment, where "this" is a word of the text
        body = re.sub(r'("(?:\\.|[^"\\])*"|//[^\n]*)|\bthis\b',
                      lambda m: m.group(1) or "(&self)", body)
        uses_self = uses_self or "self" in body
    if uses_self and not static and cls is not None:
        signature.insert(0, f"const {cls.type.spelling.replace('cora::', '')} &self")
        args.insert(0, "*this")
    # the first run is aux_check_inputs, later ones aux_check_late; a repeated body shares its helper
    name = "aux_check_inputs" if index == 0 else "aux_check_late"
    sig = ", ".join(signature)
    key = re.sub(r"\s*\w+(?=[,)]|$)", "", sig)
    if (key, body) in taken:  # the same checks as another function: the same helper
        return None, f"if (checks.on()) {taken[(key, body)]}({', '.join(args)});"
    k = 1
    while (name, key) in taken:
        k += 1
        name = f"{'aux_check_inputs' if index == 0 else 'aux_check_late'}_{k}"
    taken[(name, key)] = None
    taken[(key, body)] = name
    # the helper with its doc line
    doc = cls.spelling + "::" if cls is not None else ""
    helper = [f"/// Raises if the inputs of {doc}{func.spelling} are wrong.", f"void {name}({sig}) {{"]
    helper += [("" if x.strip() == "" else x) for x in body.split("\n")]
    helper += ["}", ""]
    return helper, f"if (checks.on()) {name}({', '.join(args)});"


def process(path, commands, dry, stats):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    lines = text.split("\n")
    guards = [i for i, l in enumerate(lines) if GUARD.match(l) and lines[i - 1].strip() != "// check inputs"]
    if not guards:
        return
    # the declarations come from the compiler's view of the file
    tu = ci.Index.create().parse(path, args=compile_args(path, commands), options=0)
    funcs = functions_of(tu, path)
    taken = {}
    edits, helpers = [], []
    main = next((i for i, l in enumerate(lines) if l == layout.MAIN_MARKER), None)
    # one guarded function after the other: what the script cannot move is left for a hand edit
    for g in guards:
        e = next((k for k in range(g + 1, len(lines)) if lines[k].strip() == END), None)
        func = next((f for f, a, b in funcs if a <= g + 1 <= b), None)
        try:
            if e is None or func is None:
                raise Hand("no marker or function found")
            if func.kind == ci.CursorKind.FUNCTION_TEMPLATE:
                raise Hand("a template")
            new, helper = transform(lines, g, e, func, path, taken)
            stats["moved"] += 1
        except Hand as why:
            stats["hand"].append((path, g + 1, str(why)))
            continue
        edits.append((g, e + 1, new))
        stats["helpers"] += len([x for x in helper if x.startswith("void ")])
        start = func.extent.start.line - 1
        if main is not None and start < main:  # a function of the AUXILIARY section: its helper stands above it
            while lines[start - 1].startswith("///"):
                start -= 1
            edits.append((start, start, helper))
        else:
            helpers += helper
    for g, e, new in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
        lines[g:e] = new
    if helpers:
        lines = insert_helpers(lines, helpers)
    if not dry:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


def insert_helpers(lines, helpers):
    """The helpers at the end of the AUXILIARY section (made if the file has none)."""
    # the helpers go above the main part, in a section of their own
    main = next(i for i, l in enumerate(lines) if l == layout.MAIN_MARKER)
    section = ["// Checks ".ljust(100, "-"), ""]
    aux = next((i for i, l in enumerate(lines) if l == layout.AUX_MARKER), None)
    # a file without an AUXILIARY section gets one, with its anonymous namespace
    if aux is None:
        ns = max(i for i in range(main) if re.match(r"namespace cora[\w:]* \{", lines[i]))
        new = ["", layout.AUX_MARKER, "", "namespace {", ""] + section + helpers + ["} // namespace", "", ""]
        return lines[:ns + 1] + new + [l for l in lines[ns + 1:main] if False] + lines[main:]
    close = max(i for i in range(aux, main) if lines[i].startswith("} // namespace"))
    return lines[:close] + section + helpers + lines[close:]


def main():
    # the arguments (run after input_checks_rename.py and input_checks_raise.py, then format --fix)
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("paths", nargs="*", default=["src"])
    ns = ap.parse_args()
    with open(os.path.join(ns.build_dir, "compile_commands.json"), encoding="utf-8") as f:
        commands = {c["file"]: c for c in json.load(f)}
    names = subprocess.run(["git", "ls-files", *ns.paths], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split()
    # every C++ file of the paths that the build compiles
    stats = {"moved": 0, "helpers": 0, "hand": []}
    for name in names:
        path = os.path.join(ROOT, name)
        if name.endswith(".cpp") and path in commands:
            process(path, commands, ns.dry, stats)
    for item in stats["hand"]:
        print("hand:", *item)
    print(f"{stats['moved']} functions moved, {len(stats['hand'])} left for hand edits, "
          f"{stats['helpers']} helpers written")


if __name__ == "__main__":
    main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
