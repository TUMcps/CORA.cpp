"""generate_syntax_forms - the Syntax block of an operation lists every call form (#397)

Rewrites the Syntax block of each library file whose operation scripts/ci/syntax_forms.py can read
from the declarations: one line per form, the forms that the block lacks added. A form follows from
a declaration: one per overload, and one per trailing default argument dropped in turn. A form the
block already lists is kept as written; a missing form is built from the listed form of its overload
(fewer or more arguments, the same receiver, result and argument names as the Inputs block) or, for
an overload that has none, from the declaration. Only comments change; a second run changes nothing.

Syntax:
          python scripts/ci/generate_syntax_forms.py [--check] [--review] [--skipped] [PATH ...]

Inputs:
          PATH - the files to rewrite; default: every library file under src/
          --check - change nothing, list the files whose block would change, exit 1 if there are any
          --review - also list the generated forms that need a look (a guessed receiver, a missing input)
          --skipped - also list the files that are not counted, each with its reason

Outputs:
          the files rewritten (or, with --check, the files that would be), then a count

See also: scripts/ci/syntax_forms.py, scripts/ci/layout.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import os
import re
import subprocess
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import syntax_forms  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--skipped", action="store_true")
    args = parser.parse_args(argv)
    root = syntax_forms.ROOT
    # the files: the given ones, or every library file under src/
    paths = args.paths or sorted(subprocess.run(["git", "ls-files", "src"], cwd=root, capture_output=True,
                                                text=True, check=True).stdout.split())
    changed, added, review, counted, skipped = [], 0, [], 0, []
    for path in paths:
        if not path.endswith((".cpp", ".py")):
            continue
        with open(os.path.join(root, path), encoding="utf-8") as handle:
            text = handle.read()
        lines = text.split("\n")
        # counted, or skipped with its reason
        reason = syntax_forms.declared(path, lines, root)[1]
        skipped += [f"{path}: {reason}"] if reason else []
        counted += not reason
        # the rewritten file, if its block changes
        new, extra, notes = rewrite(path, lines, root)
        if new is None or new == lines:
            continue
        changed.append(path)
        added += extra
        review += [f"{path}: {note}" for note in notes]
        if not args.check:
            with open(os.path.join(root, path), "w", encoding="utf-8") as handle:
                handle.write("\n".join(new))
    for path in changed:
        print(path)
    if args.review:
        print("\n".join(review))
    if args.skipped:
        print("\n".join(skipped))
    print(f"{counted} files counted, {len(skipped)} skipped, {len(changed)} rewritten, {added} forms added",
          file=sys.stderr)
    return 1 if args.check and changed else 0


def rewrite(path, lines, root):
    """(the file's lines with the new Syntax block, forms added, review notes), or (None, 0, []) when
    the file is not counted or has no Syntax block."""
    found, reason = syntax_forms.declared(path, lines, root)
    where = block_span(lines)
    if reason or not found or where is None or path.endswith(".py"):
        return None, 0, []
    first, last = where
    body = [strip_sign(line) for line in lines[first:last]]
    listed = syntax_forms.listed_forms(body)
    forms = [parse_form(text, found[0].name) for text in listed]
    # the forms of the declarations, matched with the listed ones
    slots = match(found, forms)
    # the left side of a form: that of a listed form of an overload with the same result type

    # the left side of a form
    results = {}
    for slot in slots:
        if slot["form"] is not None and slot["form"]["lhs"] is not None:
            results.setdefault(result_type(slot["decl"]), slot["form"]["lhs"])
    for slot in slots:
        slot["lhs"] = results.get(result_type(slot["decl"]),
                                  next(iter(results.values()), None) if returns_value(slot["decl"]) else "")
        if slot["lhs"] is None:
            slot["lhs"] = out_name(lines) + " = "

    # the forms to add, if the block lists fewer than the declarations give
    unmatched = [s for s in slots if s["form"] is None]
    notes = []
    add = len(listed) < syntax_forms.wanted(found)
    template = next((f for f in forms if f["lhs"] is not None or f["prefix"]), None)
    names = inputs_names(lines)
    out = []
    if add:
        for slot in slots:
            if slot["form"] is None:
                slot["text"] = build(slot, template, lines, names, notes)
            out.append(slot["text"] if slot["form"] is None else slot["form"]["text"])
        out.extend(f["text"] for f in forms if f not in [s["form"] for s in slots])
    else:
        out = [f["text"] for f in forms]

    # an overload that repeats optional arguments keeps its full call only
    drop = syntax_forms.repeated(syntax_forms.calls_of(out))
    out = [text for k, text in enumerate(out) if k not in drop]

    # the new block, one form per line
    block = layout_block(out, path)
    new = lines[:first] + block + lines[last:]
    # the inputs the new forms use that the Inputs block does not list
    missing = [n for n in notes if isinstance(n, tuple)]
    notes = [n for n in notes if isinstance(n, str)]
    new, left = add_inputs(new, missing)
    notes += [f"the Inputs block lacks {name}" for name in left]
    return new, len(unmatched) if add else 0, notes


def block_span(lines):
    """(first, last) of the lines under the Syntax label, last exclusive; None without a block."""
    for i, line in enumerate(lines):  # noqa: B007 (i is used after the loop)
        if re.match(r"^(// |# )?Syntax:\s*$", line):
            break
    else:
        return None
    k = i + 1
    while k < len(lines) and lines[k].startswith(("//", "#")) and strip_sign(lines[k]).strip():
        k += 1
    return i + 1, k


def strip_sign(line):
    """A line of a C++ header comment without its comment sign."""
    return re.sub(r"^// ?", "", line)


def parse_form(text, op):
    """A listed form as parts: the left side up to `=`, the receiver prefix, the arguments."""
    text = text.rstrip(";").strip()
    equals = [k for k, c in enumerate(text) if c == "=" and text[k - 1:k + 1] not in ("==", "<=", ">=", "!=")
              and text[k + 1:k + 2] != "="]
    cut = equals[0] + 1 if equals and "(" in text[equals[0]:] and "(" not in text[:equals[0]] else 0
    lhs, call = (text[:cut].strip() + " ", text[cut:].strip()) if cut else (None, text)
    found = re.match(r"^(?P<prefix>(?:[\w\.\[\]]+(?:\.|->|::))?)(?P<name>\w+)\((?P<args>.*)\)$", call)
    form = {"text": text + ";", "lhs": lhs, "prefix": None, "args": None, "static": False}
    if found and found.group("name") == op:
        args = [a.strip() for a in syntax_forms.split_top(found.group("args"), ",") if a.strip()]
        form.update(prefix=found.group("prefix"), args=args, static=found.group("prefix").endswith("::"))
    return form


def match(found, forms):
    """The slots of the declared forms in order, each with the listed form that stands for it (or None):
    a first pass that compares the argument names with the declaration's, a second by count."""
    slots = []
    taken = []
    for decl in found:
        names = distinct_names(decl, taken)
        taken.append((decl, names))
        for k in range(len(decl.forms[0]), len(decl.params) + 1):
            slots.append({"decl": decl, "names": names[:k], "all": names, "form": None, "text": None})
    # each listed form goes to the declared form of its argument count that shares most argument names
    pairs = []
    for k, form in enumerate(forms):
        if form["args"] is None:
            continue
        for j, slot in enumerate(slots):
            if len(form["args"]) == len(slot["names"]) and (form["static"] == slot["decl"].static
                                                            or not slot["decl"].member):
                score = sum(a == b for a, b in zip(form["args"], slot["names"], strict=False))
                pairs.append((-score, k, j))
    taken = set()
    for _, k, j in sorted(pairs):
        if k not in taken and slots[j]["form"] is None:
            slots[j]["form"] = forms[k]
            taken.add(k)
    # the arguments of the longest listed form of each overload extend or cut to the other forms of it
    for decl in found:
        listed = [s["form"]["args"] for s in slots if s["decl"] is decl and s["form"] is not None]
        for slot in slots:
            if slot["decl"] is decl:
                slot["base"] = max(listed, key=len) if listed else None
    return slots


def distinct_names(decl, taken):
    """The parameter names of an overload, the one that differs in type from an earlier overload with the
    same names renamed by its type: S, S_zonotope."""
    names = overload_names(decl)
    for other, others in taken:
        if others == names and other.static == decl.static:
            for k, (mine, theirs) in enumerate(zip(decl.params, other.params, strict=False)):
                if short_type(mine[2]) != short_type(theirs[2]):
                    names = names[:k] + [f"{names[k]}_{short_type(mine[2])}"] + names[k + 1:]
                    break
    return names


def short_type(text):
    """The class of a parameter's type in snake case: `const ConZonotope &S` -> con_zonotope."""
    core = re.sub(r"std::(optional|vector)<(.*)>", r"\2", text)
    core = re.sub(r"\b(const|struct)\b|[&*]", "", core).strip()
    core = re.sub(r"\s+\w+$", "", core).split("::")[-1]
    return re.sub(r"(?<!^)(?=[A-Z])", "_", core).lower()


def build(slot, template, lines, names, notes):
    """The text of a form that the block lacks, from the listed form of the same overload or the declaration."""
    overload = slot["decl"]
    # the arguments: the longest listed form of this overload, extended or cut to the count
    args = list(slot["names"])
    base = slot.get("base")
    if base is not None:
        args = (base + [n for n in slot["all"][len(base):]])[:len(slot["names"])]
    lhs = slot["lhs"]
    if overload.static:
        prefix = scope_name(overload) + "::"
    elif not overload.member:
        prefix = template["prefix"] if template and template["prefix"] else ""
    elif template and template["prefix"] and not template["static"]:
        prefix = template["prefix"]
    else:
        prefix = "obj."
        notes.append(f"{overload.name}({', '.join(args)}): the receiver is a guess (obj)")
    for arg in args:
        if re.fullmatch(r"[A-Za-z_]\w*", arg) and arg not in names:
            notes.append((arg, dict(zip(slot["all"], (q[2] for q in overload.params), strict=False)).get(arg)))
    return f"{lhs}{prefix}{overload.name}({', '.join(args)});"


def add_inputs(lines, missing):
    """The lines with an Inputs entry for each (name, type) that the block lacks; (lines, names not added)."""

    # the phrase for the type of each missing name
    wanted = {}
    for name, text in missing:
        wanted.setdefault(name, [])
        if text and describe(text) not in wanted[name]:
            wanted[name].append(describe(text))
    if not wanted:
        return lines, []

    # the end of the Inputs block
    at = next((i for i, line in enumerate(lines) if re.match(r"^(// |# )?Inputs:\s*$", line)), None)
    if at is None:
        return lines, sorted(wanted)
    sign = "// " if lines[at].startswith("//") else ""
    end = at + 1
    while end < len(lines) and strip_sign(lines[end]).strip() and (lines[end].startswith("//") or sign == ""):
        end += 1

    # one entry per missing name; a lone dash stands for no inputs and goes
    entries, left = [], []
    for name, texts in wanted.items():
        if not texts:
            left.append(name)
            continue
        entries.append(f"{sign}{' ' * 10}{name} - {' or '.join(texts)}")
    if strip_sign(lines[at + 1]).strip() == "-":
        return lines[:at + 1] + entries + lines[end:], left
    return lines[:end] + entries + lines[end:], left


def describe(text):
    """A short phrase for the type of a parameter, `a zonotope`, `an integer`, with `optional` for a default."""
    optional = "optional" if re.search(r"optional<", text) or "Tol" in text else ""
    core = re.sub(r"std::optional<(.*)>", r"\1", text)
    core = re.sub(r"\b(const|struct)\b|[&*]", "", core).strip()
    core = re.sub(r"\s+\w+$", "", core).strip() if re.search(r"[A-Za-z_>]\s+\w+$", core) else core
    simple = {"double": "a number", "bool": "a flag", "int": "an integer", "int64_t": "an integer",
              "size_t": "an integer", "std::string": "a string", "Tensor": "a tensor", "Tol": "a tolerance",
              "Interval": "a box (an interval)", "Rng": "a random generator"}
    if core in simple:
        phrase = simple[core]
    elif core.startswith("std::vector<"):
        inner = core[len("std::vector<"):-1].strip()
        phrase = "a list of " + inner.replace("Tensor", "tensors")
    elif core.startswith("std::function"):
        phrase = "a callback"
    else:
        name = core.split("::")[-1]
        words = re.findall(r"[A-Z][a-z0-9]*|[A-Z]+(?![a-z])", name)
        phrase = ("an " if name[:1] in "AEIOU" else "a ") + (name.lower() if len(words) < 2 else name)
    return phrase + ("; optional" if optional else "")


def overload_names(decl):
    """The parameter names of a declaration."""
    return [p[0] for p in decl.params]


def scope_name(decl):
    """The class of a declaration (its last scope)."""
    return decl.scope.split("::")[-1]


def result_type(decl):
    """The result type of a declaration without qualifiers."""
    return re.sub(r"\b(static|virtual|inline|const|constexpr)\b|[&*]", "", decl.returns).strip()


def returns_value(decl):
    """Whether a declaration returns something."""
    return decl.returns.split()[-1:] != ["void"]


def out_name(lines):
    """The first name of the Outputs block, or `res`."""
    for i, line in enumerate(lines):
        if re.match(r"^(// |# )?Outputs:\s*$", line):
            body = strip_sign(lines[i + 1]).strip() if i + 1 < len(lines) else ""
            name = re.match(r"([A-Za-z_]\w*)", body)
            return name.group(1) if name else "res"
    return "res"


def inputs_names(lines):
    """The names the Inputs block lists (before the ` - `)."""
    out = set()
    for i, line in enumerate(lines):
        if re.match(r"^(// |# )?Inputs:\s*$", line):
            for k in range(i + 1, len(lines)):
                text = strip_sign(lines[k])
                if not lines[k].startswith(("//", "#")) or not text.strip():
                    break
                head = text.split(" - ")[0]
                out.update(re.findall(r"[A-Za-z_]\w*", head))
            break
    return out


def layout_block(forms, path):
    """The lines of the Syntax block: one form per line, a long form continued on a deeper line."""
    sign = "// " if path.endswith(".cpp") else ""
    limit = 100
    out = []
    for text in forms:
        line = sign + " " * 10 + text
        if len(line) <= limit:
            out.append(line)
            continue
        # break after a comma of the argument list
        indent = sign + " " * 12
        current = sign + " " * 10
        for word in re.split(r"(?<=,) ", text):
            if len(current) + len(word) + 1 > limit and current.strip():
                out.append(current.rstrip())
                current = indent
            current += word + " "
        out.append(current.rstrip())
    return out


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
