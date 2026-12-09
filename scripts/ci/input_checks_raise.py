"""input_checks_raise - the refusal helpers of the input checks raise themselves (#394)

A helper that returned a `detail::Refusal` (an optional error id and message) for its caller to
raise is now a `check` helper: it raises through CORA_FAIL, and its caller runs it inside the block
of the input checks, `if (checks.on()) priv_check_pair(...);`. Where the callers named the public
operation in front of the message (`"contains: " + refusal->second`), the helper takes the name as a
last argument `const char *operation` and prefixes it, so every message stays the same. Idempotent;
what it cannot convert is left as it is, for a hand edit (grep for `Refusal`).

Syntax:
          python3 scripts/ci/input_checks_raise.py          rewrite the tracked files
          python3 scripts/ci/input_checks_raise.py --dry    only count

Outputs:
          the numbers of helpers, call sites and returns converted

See also: scripts/ci/input_checks_rename.py, docs/CONTRIBUTING.md (Conventions)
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


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TYPE = r"(?:const )?(?:detail::)?Refusal"
OPTIONAL = r"std::optional<std::pair<Error::Id, std::string>>"
HELPER = re.compile(rf"^(?:inline )?(?:{TYPE}|{OPTIONAL})\s+(\w+)\s*\(", re.M)
DECL = re.compile(r"^(\s*)(?:const )?(?:detail::)?(?:Refusal|auto)\s+(\w+)\s*=\s*(.*?);[ \t]*\n", re.M | re.S)
CHECK = r"CORA_CHECK\(\s*!{v},\s*{v}->first,\s*\[&\] \{{\s*return (?:(\"[^\"]*\") \+ )?{v}->second;\s*\}}\);[ \t]*\n"


# ------------------------------------------  the text  ------------------------------------------ #

def key(name, path):
    """A helper of an anonymous namespace belongs to its file, any other to the whole tree."""
    return (path, name) if name.startswith("aux_") else name


def new_name(name):
    """The raising helper: aux_refusal -> aux_check_inputs, aux_point_refusal -> aux_check_point,
    priv_pair_refusal -> priv_check_pair, project_high_dim_refusal -> check_project_high_dim."""
    if name == "aux_refusal":
        return "aux_check_inputs"
    if name == "priv_refusal":
        return "priv_check_data"
    if name == "refusal":
        return "check_operands"
    stem = name[:-len("_refusal")] if name.endswith("_refusal") else name
    head, _, rest = stem.partition("_")
    return f"{head}_check_{rest}" if head in ("aux", "priv") else f"check_{stem}"


def depth_end(text, start, opener, closer):
    """The index after the bracket that closes the one at `start`."""
    depth = 0
    for k in range(start, len(text)):
        depth += text[k] == opener
        depth -= text[k] == closer
        if depth == 0:
            return k + 1
    return len(text)


def split_top(text):
    """The comma-separated parts of text at bracket depth 0."""
    parts, depth, last = [], 0, 0
    for k, c in enumerate(text):
        depth += c in "([{<" and not (c == "<" and text[k - 1:k + 1] == "<<")
        depth -= c in ")]}>" and not (c == ">" and text[k - 1:k] == "-")
        if c == "," and depth == 0:
            parts.append(text[last:k])
            last = k + 1
    return parts + [text[last:]]


# ---------------------------------------  the call sites  --------------------------------------- #

def call_sites(text, helpers):
    """(start, end, [(call expression, ...)], prefix literal or None, indent) of every group of refusals
    that one check raises: `Refusal r = A(...); if (!r) r = B(...); CORA_CHECK(!r, r->first, ...)`."""
    call = rf"\s*(?:detail::)?(?:{'|'.join(helpers)})\b"
    found = []
    for m in DECL.finditer(text):
        if not re.match(call, m.group(3)):
            continue
        v, pending, pos, flushed = m.group(2), [m.group(3).strip()], m.end(), None
        comment = r"(?:[ \t]*//[^\n]*\n)*"
        while True:
            c = re.match(comment + "[ \\t]*" + CHECK.format(v=v), text[pos:])
            a = re.match(comment + rf"[ \t]*(?:if \(!{v}\) )?{v} =\s*([^;]*);[ \t]*\n", text[pos:], re.S)
            if c:
                first = m.start() if flushed is None else flushed[0]
                found.append((first, pos + c.end(), pending, c.group(1), m.group(1)))
                flushed, pending, pos = (pos + c.end(),), [], pos + c.end()
            elif a and re.match(call, a.group(1)):
                pending.append(a.group(1).strip())
                pos += a.end()
            else:
                break
    taken = [(f[0], f[1]) for f in found]
    for m in re.finditer(r"^([ \t]*)(\w+) =\s*([^;]*);[ \t]*\n", text, re.M | re.S):  # a variable reused
        if not re.match(call, m.group(3)) or any(a <= m.start() < b for a, b in taken):
            continue
        v, pending, pos = m.group(2), [m.group(3).strip()], m.end()
        c = re.match(r"(?:[ \t]*//[^\n]*\n)*[ \t]*" + CHECK.format(v=v), text[pos:])
        if c:
            found.append((m.start(), pos + c.end(), pending, c.group(1), m.group(1)))
    return found


def convert_text(text, path, helpers, prefixed, stats):
    """The call sites of a file: `if (checks.on()) call(..., prefix);`, one per refusal of a group."""
    out = text
    for start, end, calls, prefix, indent in sorted(call_sites(text, helpers), key=lambda x: -x[0]):
        lines = []
        for expr in calls:
            name = re.match(r"\s*(?:detail::)?(\w+)", expr).group(1)
            if prefix is not None:
                expr = expr[:-1] + ", " + prefix + ")"
                prefixed.add(key(name, path))
            lines.append(f"{indent}if (checks.on()) {expr};\n")
        out = out[:start] + "".join(lines) + out[end:]
        stats["sites"] += len(calls)
    return out


# ---------------------------------------  the helpers  ------------------------------------------ #

RETURN = re.compile(r"\breturn\b\s*")


def convert_helper(body, helpers, operation):
    """The body of a helper: the returns of a refusal raise, the returns of nothing end it."""
    # a refusal passed on (`if (const Refusal r = h(...)) return r;`): the call raises it
    names = "|".join(helpers)
    passed = rf"if \((?:const )?(?:detail::)?Refusal (\w+) =\s*((?:detail::)?(?:{names})\(.*?\))\)\s*return \1;"
    body = re.sub(passed, lambda m: m.group(2) + ";", body, flags=re.S)
    # the returns of the body, one by one
    out, k = [], 0
    for m in RETURN.finditer(body):
        if m.start() < k:
            continue
        semi_at = m.end()
        depth = 0
        while semi_at < len(body) and not (body[semi_at] == ";" and depth == 0):
            depth += body[semi_at] in "([{"
            depth -= body[semi_at] in ")]}"
            semi_at += 1
        expr = body[m.end():semi_at].strip()
        out.append(body[k:m.start()])
        k = semi_at + 1
        # what the return gives back decides how it is rewritten
        pair = re.match(r"(?:std::pair\{|\{|(?:detail::)?Refusal\(\s*std::pair\{|std::pair<[^>]*>\{)", expr)
        if expr == "std::nullopt":
            out.append("return;")
        elif pair and expr.endswith(("}", "})")):
            inner = expr[expr.index("{") + 1:expr.rindex("}")]
            ident, message = (p.strip() for p in (inner.split(",", 1)))
            if operation:
                message = f'std::string(operation) + ": " + ({message})'
            out.append(f"CORA_FAIL({ident}, {message});")
        elif re.match(rf"(?:detail::)?(?:{'|'.join(helpers)})\(", expr):
            call = expr[:-1] + ", operation)" if operation else expr
            last = not body[semi_at + 1:].strip().strip("}").strip()
            out.append(call + ";" if last else "{ " + call + "; return; }")
        else:
            out.append(body[m.start():semi_at + 1])  # a return that stays: for a hand edit
    out.append(body[k:])
    return re.sub(r"\n[ \t]*return;\n\}", "\n}", "".join(out))


def convert_definitions(text, path, helpers, prefixed, stats):
    """The definitions and declarations of the helpers in a file."""
    # each helper: its signature, then its body
    pos, out = 0, []
    for m in HELPER.finditer(text):
        name = m.group(1)
        if name not in helpers or m.start() < pos:
            continue
        # the parameter list, then a body or a semicolon
        paren_end = depth_end(text, m.end() - 1, "(", ")")
        params = text[m.end():paren_end - 1]
        after = text[paren_end:]
        stop = re.match(r"\s*(?:const)?\s*([;{])", after)
        operation = key(name, path) in prefixed
        if operation:
            params = params.rstrip() + (", " if params.strip() else "") + "const char *operation"
        head = f"void {helpers[name]}({params})"
        if stop and stop.group(1) == ";":
            out += [text[pos:m.start()], head]
            pos = paren_end
        elif stop:
            body_end = depth_end(text, paren_end + stop.end() - 1, "{", "}")
            body = text[paren_end + stop.end():body_end]
            out += [text[pos:m.start()], head, text[paren_end:paren_end + stop.end()],
                    convert_helper(body, helpers, operation)]
            pos = body_end
        else:
            continue
        stats["helpers"] += 1  # counted per definition and declaration
    out.append(text[pos:])
    return "".join(out)


def rename_uses(text, helpers):
    for old, new in helpers.items():
        pattern = rf"\b{old}\b(?=\()" if old == "refusal" else rf"\b{old}\b"  # `refusal` is a variable too
        text = re.sub(pattern, new, text)
    return text


# ----------------------------------------  AUXILIARY  ------------------------------------------- #

def tracked():
    names = subprocess.run(["git", "ls-files", "src", "include", "tests"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout
    return [n for n in names.splitlines() if n.endswith((".cpp", ".h"))]


# ===========================================  MAIN  =========================================== #

def main():
    # the texts of all files first: a helper is renamed in every file that calls it
    texts = {}
    for name in tracked():
        with open(os.path.join(ROOT, name), encoding="utf-8") as f:
            texts[name] = f.read()
    helpers = {n: new_name(n) for t in texts.values() for n in HELPER.findall(t) }
    stats = {"helpers": 0, "sites": 0}
    prefixed = set()
    for name in texts:
        texts[name] = convert_text(texts[name], name, helpers, prefixed, stats)
    for name in texts:
        texts[name] = convert_definitions(texts[name], name, helpers, prefixed, stats)
        texts[name] = rename_uses(texts[name], helpers)
    if "--dry" not in sys.argv:
        for name, text in texts.items():
            with open(os.path.join(ROOT, name), "w", encoding="utf-8") as f:
                f.write(text)
    print(f"{stats['helpers']} helper definitions, {stats['sites']} call sites; "
          f"{len(prefixed)} helpers take the operation name")


if __name__ == "__main__":
    main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
