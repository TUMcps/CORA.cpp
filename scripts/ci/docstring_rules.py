"""docstring_rules - the rules for the docstring of a library file: calls, entries, shapes, values (#380)

A library file (src/, include/) has a docstring that a reader who has never seen CORA can use: one
call per line under Syntax, one `name - text` entry per line under Inputs and Outputs, the shape of
every tensor, the admissible values of every string, the defining equation of a class on its own line,
no `Operations:` section, no description in terms of CORA, no placeholder, an `Interval` called an
interval, never a box, and a `Guarantee: exact | outer | inner` line, where there is one, that does not
call an enclosure exact. layout.py calls
`check` for every file; the files that do not follow the rules yet are listed in
scripts/ci/docstring_unconverted.txt, which may only shrink: a listed file is exempt, a file that is
not listed follows every rule, and a listed file that follows all of them has to leave the list.

Syntax:
          issues = check(rel_path, lines)             the problems of one file, [] for a listed file
          issues = file_issues(rel_path, lines)       the problems of one file, listed or not
          python scripts/ci/docstring_rules.py [--init | --shrink | --guarantees]

Inputs:
          rel_path - the path of the file relative to the repository
          lines - the lines of the file, without line breaks
          --init - write the list from the tree, once (a new file is never added afterwards)
          --shrink - remove the files that follow the rules from the list
          --guarantees - count the 'Guarantee:' lines by value, and the files with a CORA tag without one

Outputs:
          the messages, each saying what to do; without a flag the number of listed files per folder

See also: scripts/ci/layout.py, scripts/ci/syntax_forms.py, tests/global/test_layout.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   14-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import ast
import collections
import os
import re
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layout  # noqa: E402
import syntax_forms  # noqa: E402


ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

LIST_FILE = os.path.join(ROOT, "scripts", "ci", "docstring_unconverted.txt")


def applies(path):
    """Whether the rules cover a file: a C++ or Python library file (src/, include/)."""
    return path.startswith(("src/", "include/")) and path.endswith((".cpp", ".h", ".py"))


def unconverted():
    """The files that are exempt from the rules (the list may only shrink)."""
    try:
        with open(LIST_FILE, encoding="utf-8") as handle:
            return {line.strip() for line in handle if line.strip()}
    except OSError:
        return set()


def check(path, lines):
    """The problems of a file under the rules: for a listed file only those of the wording of an interval
    (and a request to leave the list if it follows all the others), else all of them."""
    if not applies(path):
        return []
    found, wording = file_issues(path, lines), interval_wording(path, lines) + guarantee_issues(path, lines)
    if path in unconverted():
        name = os.path.relpath(LIST_FILE, ROOT)
        return wording + ([] if found else [f"the file follows the docstring rules: remove it from {name} "
                                            "(python scripts/ci/docstring_rules.py --shrink)"])
    return found + wording


def file_issues(path, lines):
    """The problems of a file under every rule, whether it is listed or not."""
    lang = "py" if path.endswith(".py") else "cpp"
    blocks = layout.read_header(lines, "doc" if lang == "py" else "//")
    if not blocks:
        return []
    body, start = blocks[0].texts, blocks[0].start
    sections = layout.split_blocks(body)
    # differentiability is measured per operation, never a line of the docstring
    issues = []
    check_first_line(path, body, issues)
    check_operations(body, sections, start, issues)
    check_syntax(body, sections, start, issues)
    check_entries(body, sections, start, issues)
    check_declarations(path, lines, body, sections, start, issues)
    check_wording(path, lines, body, lang, issues)
    check_class_pair(path, lines, body, sections, issues)
    return issues


# The first line -----------------------------------------------------------------------------------

PLACEHOLDER = re.compile(r"^(?:\w*_)?([a-z]+) - the \1 of [A-Z]\w*\b")

# what an entry says about its default, after what the argument is
OPTIONAL = re.compile(r"(?:; optional\b.*| \(optional\b[^)]*\):?)$")

TYPE_ONLY = re.compile(r"^[\w., ]+ - an? (?:std::\S+|[A-Z][a-z]\w*)$")

POSSESSIVE = re.compile(r"\bCORA(?:Lean)?'s\b|\bas CORA(?:Lean)?\b(?![.:\w])")

ORACLE_FILES = ("src/global/oracle/", "include/cora/global/oracle/", "src/global/backend/",
                "include/cora/global/backend/")


def check_first_line(path, body, issues):
    """The first line says what the file is: no '<name> - the <name> of <Class>', no 'as CORA's ...'."""
    if PLACEHOLDER.match(body[0]):
        issues.append("line 1: the first line is a placeholder ('the <name> of <Class>'): say what the function "
                      "computes")
    if mentions_cora(path, body[0]):
        issues.append("line 1: the first line describes the file in terms of CORA or CORALean ('as CORA's ...'): "
                      "say what the code is and does; the provenance is in the CORA tags")


def mentions_cora(path, text):
    """Whether a line of a file outside the oracle compares the code with CORA or CORALean."""
    if path.startswith(ORACLE_FILES):
        return False
    return bool(POSSESSIVE.search(text)) and "cora-differences.md" not in text


def check_wording(path, lines, body, lang, issues):
    """Neither the docstring nor a `///` comment describes the code in terms of CORA or CORALean, and no entry
    only repeats the type. A paragraph that points to docs/cora-differences.md may name the difference."""
    # the paragraphs of the docstring, up to the references
    first = 1
    for k in range(1, len(body) + 1):
        if k < len(body) and body[k].strip():
            continue
        text = " ".join(line.strip() for line in body[first:k])
        if text.startswith("References:"):
            break
        if mentions_cora(path, text) and not text.startswith("See also:"):
            issues.append(f"line {first + 1}: the docstring describes the code in terms of CORA or CORALean; say "
                          "what it does (a difference to CORA is pointed to in docs/cora-differences.md)")
        first = k + 1
    # the entries of the inputs and outputs
    for k, line in enumerate(body):
        if TYPE_ONLY.match(OPTIONAL.sub("", line.strip())):
            issues.append(f"line {k + 1}: the entry '{line.strip()}' only repeats the type: say what it is")
    if lang != "cpp":
        return
    # the doc comments of the declarations
    for i, line in enumerate(lines):
        if line.lstrip().startswith("///") and mentions_cora(path, line):
            issues.append(f"line {i + 1}: a doc comment describes the code in terms of CORA or CORALean; say "
                          "what it does (a difference to CORA is pointed to in docs/cora-differences.md)")


def check_operations(body, sections, start, issues):
    """A file's docstring has no 'Operations:' section: the declarations and the file names say it."""
    for label, first, _ in sections:
        if label == "Operations":
            issues.append(f"line {start + first + 1}: no 'Operations:' section in a docstring: the header's "
                          "declarations and the folder's file names say it")


# Syntax -------------------------------------------------------------------------------------------

OPERATOR_START = re.compile(r"^(?:[=+*/<>&|?:^%!]|-(?:\s|=|$))")

MANY_CALLS = re.compile(r";\s+\S|[);]\s{3,}[A-Za-z_]")


def check_syntax(body, sections, start, issues):
    """Under Syntax: one call per line; a call too long for a line breaks after a comma, the continuation
    is indented deeper; no line is only `=` or starts with an operator."""
    for label, first, last in sections:
        if label != "Syntax":
            continue
        for k in range(first + 1, last + 1):
            text, indent = body[k].strip(), len(body[k]) - len(body[k].lstrip())
            if not text:
                continue
            if indent > layout.CONTENT_INDENT:
                if not body[k - 1].rstrip().endswith(","):
                    issues.append(f"line {start + k + 1}: a call breaks after a comma; the line above does not "
                                  "end with one")
            elif OPERATOR_START.match(text) or text.endswith(("=", "(", "{")):
                issues.append(f"line {start + k + 1}: a call is written on one line or breaks after a comma, "
                              "never before or after an operator or '='")
            if indent <= layout.CONTENT_INDENT and MANY_CALLS.search(text.rstrip(";")):
                issues.append(f"line {start + k + 1}: one call per line under Syntax")


# Inputs and Outputs -------------------------------------------------------------------------------

ENTRY = re.compile(r"^[^\s,;()]+ - \S|^-$")

SECOND_ENTRY = re.compile(r"[;.]\s+[A-Za-z_]\w*(?:, [A-Za-z_]\w*)* - [a-z]|\),\s+[A-Za-z_]\w*(?:, \w+)* \(")

ONLY_A_TYPE = re.compile(r"^(?:an? |the )?(?:const )?(?:std::[\w:<>,\s*&]+|Tensor|Mask|bool|boolean|double|float|int|"
                         r"int64_t|size_t|Shape|string|str|number|integer)$")

SHAPE_ITEM = re.compile(r"^(?:\.\.\.|\w+\.\.\.|\w{1,4}(?:\s*[-+*^/]\s*\w+)*)$")


def entries(body, sections, name):
    """[(first line index, entry text with its continuation lines)] of the Inputs or Outputs block."""
    found = []
    for label, first, last in sections:
        if label != name:
            continue
        for k in range(first + 1, last + 1):
            indent = len(body[k]) - len(body[k].lstrip())
            if indent > layout.CONTENT_INDENT and found:
                found[-1][1].append(body[k].strip())
            elif body[k].strip():
                found.append((k, [body[k].strip()]))
    return [(k, " ".join(parts), parts) for k, parts in found]


def check_entries(body, sections, start, issues):
    """Under Inputs and Outputs every line is one `name - text` entry or a deeper continuation, the first
    line included; an entry is no bare type."""
    for label, first, last in sections:
        if label not in ("Inputs", "Outputs"):
            continue
        for k in range(first + 1, last + 1):
            text, indent = body[k].strip(), len(body[k]) - len(body[k].lstrip())
            if not text or indent > layout.CONTENT_INDENT:
                continue
            if not ENTRY.match(text):
                issues.append(f"line {start + k + 1}: one `name - text` entry per line under {label}, never "
                              "`a, b - text` or a list of names")
            elif SECOND_ENTRY.search(text):
                issues.append(f"line {start + k + 1}: two entries on one line under {label}: one per line")
    for name in ("Inputs", "Outputs"):
        for k, text, _ in entries(body, sections, name):
            rest = text.split(" - ", 1)[1] if " - " in text else ""
            if ONLY_A_TYPE.match(OPTIONAL.sub("", rest.strip())):
                issues.append(f"line {start + k + 1}: the entry is only a type: say what the {name[:-1].lower()}"
                              " is")


def has_shape(text):
    """Whether an entry states a shape: a parenthesis of dimensions such as (batch..., n) or (n, m)."""
    for group in re.findall(r"\(([^()]*)\)", text):
        if all(SHAPE_ITEM.match(item.strip()) for item in group.split(",") if item.strip()) and (
                group.strip() or "()" in text):
            return True
    return False


# Declarations (shape, values) ---------------------------------------------------------------------

TENSOR_TYPE = re.compile(r"^(?:const\s+)?(?:std::optional<)?(?:const\s+)?(?:Tensor|Mask)\s*[&>]*\s*[&]?$")

STRING_TYPE = re.compile(r"^(?:const\s+)?std::string\s*&?$")


def declarations(path, lines):
    """([parameters of each overload of the file's main function, as (name, has default, type text)], the return
    type texts), or None where the declarations cannot be read (a private file not converted to the
    step rules yet, listed in steps_unconverted.txt, is exempt)."""
    if path.endswith(".py"):
        return python_declaration(path, lines)
    if not (path.endswith(".cpp") and path.startswith("src/")):
        return None
    parts = path.split("/")
    stem = os.path.splitext(parts[-1])[0]
    if "python" in parts or ("private" in parts and path in layout.steps_unconverted()):
        return None
    if stem == parts[-2] or layout.constructor_class(path):
        return constructors(path, stem)
    found, reason = syntax_forms.declared(path, lines)
    if reason or not found:
        return None
    return [list(decl.params) for decl in found], [d.returns for d in found]


def constructors(path, stem):
    """The parameters of the constructors of the class of its folder, from the public section of its header."""
    header = os.path.join(ROOT, "include", "cora", path[len("src/"):].rsplit(".", 1)[0] + ".h")
    text = syntax_forms.read(header)
    if not text:
        return None
    code = syntax_forms.blank_comments(text)
    cls = next((m for m in re.finditer(r"\b(class|struct)\s+(\w+)[^;{]*\{", code)
                if m.group(2).lower() == stem.replace("_", "").lower()), None)
    if cls is None:
        return None
    name = cls.group(2)
    overloads, access = [], "public" if cls.group(1) == "struct" else "private"
    for m in re.finditer(r"^ {2}(public|private|protected):|(?<![\w:~])(?:explicit\s+)?" + name + r"\s*\(",
                         code[cls.end():], re.M):
        if m.group(1):
            access = m.group(1)
            continue
        close = syntax_forms.matching(code, cls.end() + m.end() - 1)
        text_params = code[cls.end() + m.end():close]
        listed = syntax_forms.parse_params(text_params)
        # a copy or move, and the private constructors of the library, are no call of a user
        if access != "public" or any(t.startswith(("Unchecked", "const Unchecked")) or t.endswith("&&")
                                     for _, _, t in listed) \
                or (len(listed) == 1 and name in listed[0][2] and "&" in listed[0][2]):
            continue
        overloads.append(listed)
    return overloads, [name]


def python_declaration(path, lines):
    """The parameters of the function of a Python module that is named like the module (with annotations)."""
    found, reason = syntax_forms.declared_python(path, lines)
    if reason or not found:
        return None
    tree = ast.parse("\n".join(lines))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == found[0].name)
    args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
    plain = len(args) - len(node.args.defaults) - sum(d is not None for d in node.args.kw_defaults)
    params = [(a.arg, k >= plain, ast.unparse(a.annotation) if a.annotation else "") for k, a in enumerate(args)]
    return [params], [ast.unparse(node.returns) if node.returns else ""]


def kinds(overloads):
    """{name: ('tensor' | 'string', optional)} of the parameters of the overloads: a name is optional if it
    has a default or if an overload with the same other parameters leaves it out."""
    out = {}
    names = [{p[0] for p in params} for params in overloads]
    for name, has_default, text in [p for params in overloads for p in params]:
        has_default = has_default or any(name in a and name not in b and b < a for a in names for b in names)
        base = re.sub(r"\s*=.*", "", text)
        base = re.sub(rf"\b{re.escape(name)}\b\s*$", "", base).strip()
        base = re.sub(r"\s+", " ", base)
        if TENSOR_TYPE.match(base) or re.search(r"\b(?:Tensor(?!::)|ndarray|NDArray)\b", base) and "[" not in base[:1]:
            out.setdefault(name, ("tensor", has_default))
        elif STRING_TYPE.match(base) or base == "str":
            out.setdefault(name, ("string", has_default))
    return out


def check_declarations(path, lines, body, sections, start, issues):
    """Every Tensor input and output states its shape; every string input lists its values."""
    found = declarations(path, lines)
    if found is None:
        return
    overloads, returns = found
    wanted = kinds(overloads)
    inputs = {text.split(" - ")[0]: (k, text, parts) for k, text, parts in entries(body, sections, "Inputs")
              if " - " in text}
    for name, (kind, optional) in wanted.items():
        if name not in inputs:
            if kind == "tensor":
                issues.append(f"Inputs has no entry for the tensor '{name}': `{name} - what it is (shape)`")
            continue
        k, text, parts = inputs[name]
        if kind == "tensor" and not has_shape(text):
            issues.append(f"line {start + k + 1}: the tensor '{name}' states its shape: `{name} - what it is "
                          "(batch..., n)`")
        if kind == "string":
            issues += value_issues(name, optional, k, text, parts, body, start)
    # an argument with a default says that it is optional
    for name in dict.fromkeys(p[0] for params in overloads for p in params if p[1]):
        if name in inputs and "optional" not in inputs[name][1]:
            issues.append(f"line {start + inputs[name][0] + 1}: '{name}' has a default: its entry says `optional`, and "
                          "the default where it is a value")
    # the outputs: a tensor result states its shape (one of the overloads may return a bool)
    tensor_return = r"^(?:static\s+)?(?:const\s+)?(?:Tensor|Mask)\b(?!::)|^std::(?:pair|tuple)<(?:Tensor|Mask)\b(?!::)"
    results = [bool(re.match(tensor_return, r.strip())) for r in returns]
    shaped = [has_shape(text) for _, text, _ in entries(body, sections, "Outputs")]
    if any(results) and not (all(shaped) if all(results) else any(shaped)):
        for k, text, _ in entries(body, sections, "Outputs"):
            if " - " in text and not has_shape(text) and all(results):
                issues.append(f"line {start + k + 1}: a tensor output states its shape: `{text.split(' - ')[0]}"
                              " - what it is (batch..., n)`")
        if not all(results):
            issues.append("an output that is a tensor states its shape: `name - what it is (batch..., n)`")
    # a pair or a struct has outputs with names of their own
    if any(re.match(r"^(?:const\s+)?std::(?:pair|tuple)\b", r.strip()) or is_struct(path, r) for r in returns):
        for k, text, _ in entries(body, sections, "Outputs"):
            if text.startswith("res - "):
                issues.append(f"line {start + k + 1}: the outputs of a pair or a struct are named by what they "
                              "are, not `res`")


def is_struct(path, returns):
    """Whether the return type names a struct declared in a header next to the file."""
    name = re.sub(r"^(?:const\s+)?(?:\w+::)*", "", returns.strip())
    if not re.match(r"^[A-Z]\w+$", name):
        return False
    for header in syntax_forms.headers_of(path, [], ROOT):
        if re.search(rf"\bstruct\s+{name}\b[^;]*\{{", syntax_forms.read(os.path.join(ROOT, header))):
            return True
    return False


VALUE_LINE = re.compile(r'^"[^"]*"(?:, "[^"]*")*(?:\s{2,}|$)')

FREE_TEXT = re.compile(r"\bany string\b|\bfree text\b")


def value_issues(name, optional, first, text, parts, body, start):
    """The problems of the entry of a string input: its values one per line, two spaces deeper than the
    entry, the default marked, the meanings in one column."""
    if FREE_TEXT.search(text):
        return []
    values = [(k, body[k]) for k in range(first + 1, first + len(parts)) if body[k].strip().startswith('"')]
    if not values:
        return [f"line {start + first + 1}: the string '{name}' lists its admissible values, one per line "
                f'two spaces deeper (`"value" (default)   what it does`), or says "any string"']
    out = []
    # each value stands two spaces deeper than its entry
    for k, line in values:
        if len(line) - len(line.lstrip()) != layout.CONTENT_INDENT + 2:
            out.append(f"line {start + k + 1}: the values of '{name}' stand two spaces deeper than the entry")
    # the default is marked on one value, where the string has one
    marked = [k for k, line in values if "(default)" in line]
    if len(marked) > 1 or (optional and not marked):
        out.append(f"line {start + first + 1}: the default of '{name}' is marked `(default)` on exactly one value")
    columns = {meaning_column(line) for _, line in values if meaning_column(line)}
    if len(columns) > 1:
        out.append(f"line {start + first + 1}: the meanings of the values of '{name}' stand in one column")
    return out


def meaning_column(line):
    """The column where the meaning of a value line starts (after the quoted values and `(default)`), or 0."""
    m = re.match(r'^(\s*"[^"]*"(?:, "[^"]*")*(?: \(default\))?)(\s{2,})\S', line)
    return len(m.group(1)) + len(m.group(2)) if m else 0


def documented_values(body, sections):
    """{input name: its quoted values} of the string entries that list values."""
    out = {}
    for _, text, parts in entries(body, sections, "Inputs"):
        values = [v for part in parts[1:] if part.startswith('"')
                  for v in re.findall(r'"([^"]*)"', re.match(r'^(?:"[^"]*"(?:,\s*)?)+', part).group(0))]
        if values:
            out[text.split(" - ")[0]] = values
    return out


def code_text(path, lines, skip=0):
    """The code that decides the values of a file: the file without its first `skip` lines (the docstring), the
    headers it includes and the private files of its class folder."""
    folder = os.path.dirname(path)
    headers = syntax_forms.headers_of(path, lines, ROOT)
    # the definitions of the private helpers that a header declares stand beside it
    sources = [h[:-2] + ".cpp" for h in headers if os.path.basename(h).startswith("priv_") and h.endswith(".h")]
    parts = [syntax_forms.read(os.path.join(ROOT, h)) for h in headers + sources]
    parts += [syntax_forms.read(os.path.join(ROOT, folder, "private", n)) for n in
              sorted(os.listdir(os.path.join(ROOT, folder, "private")))] \
        if os.path.isdir(os.path.join(ROOT, folder, "private")) else []
    return "\n".join(["\n".join(lines[skip:])] + parts)


# the predicates whose method check_predicate_method refuses: "exact" and "approx"
PREDICATES = ("contains", "is_intersecting")


def code_values(name, text, stem=""):
    """The values that the code compares the input `name` with: `name == "v"`, `name != "v"`,
    `name.rfind("v", 0)`, `priv_type_in(name, {...})`, and the two values of
    `check_predicate_method(name)` in the file of a predicate (contains, is_intersecting)."""
    found = set(re.findall(rf'\b{re.escape(name)}\s*[=!]=\s*"([^"]*)"|"([^"]*)"\s*[=!]=\s*{re.escape(name)}\b', text))
    values = {v for pair in found for v in pair if v}
    values |= set(re.findall(rf'\b{re.escape(name)}\.rfind\("([^"]*)"', text))
    for group in re.findall(rf"priv_type_in\(\s*{re.escape(name)}\s*,\s*\{{([^}}]*)\}}", text):
        values |= set(re.findall(r'"([^"]*)"', group))
    if stem in PREDICATES and re.search(rf"check_predicate_method\(\s*{re.escape(name)}\s*\)", text):
        values |= {"exact", "approx"}
    return values


def value_mismatches(path, lines):
    """The documented values of a string input that the code does not compare it with (a typo or a value
    that is gone), and, where the code has the list of values, the values the docstring leaves out."""
    if not applies(path) or path.endswith(".py"):
        return []
    blocks = layout.read_header(lines, "//")
    if not blocks:
        return []
    documented = documented_values(blocks[0].texts, layout.split_blocks(blocks[0].texts))
    if not documented:
        return []
    text, issues = code_text(path, lines, blocks[0].end), []
    stem = os.path.splitext(os.path.basename(path))[0]
    # a documented value is a value that the code names
    for name, values in documented.items():
        known = code_values(name, text, stem)
        issues += [f"the value \"{v}\" of '{name}' does not occur in the code" for v in values
                   if f'"{v}"' not in text]
        # a list that the code holds as a whole (the predicates' methods) is documented as a whole
        if stem in PREDICATES and re.search(rf"check_predicate_method\(\s*{re.escape(name)}\s*\)", text) \
                and set(values) != known:
            issues.append(f"'{name}' lists {sorted(values)}, the code accepts {sorted(known)}")
    return issues


# The guarantee ------------------------------------------------------------------------------------

GUARANTEES = ("exact", "outer", "inner")

# an Outputs entry that describes an enclosure, which an exact result never is
ENCLOSURE_WORDS = re.compile(r"\b(?:contains?|encloses?|enclosures?|enclosing|over-?approximat\w*|superset)\b")

# an Outputs entry that describes a subset, which an outer result never is
SUBSET_WORDS = re.compile(r"\b(?:lies in|subset|inner approximation|under-?approximat\w*)\b")


def guarantee_issues(path, lines):
    """The line 'Guarantee: exact | outer | inner': once, after Outputs, never 'exact' for an output
    described as an enclosure (nor 'outer' as a subset); no 'Differentiable:' line (#428)."""
    if not applies(path):
        return []
    blocks = layout.read_header(lines, "doc" if path.endswith(".py") else "//")
    if not blocks:
        return []
    body, start = blocks[0].texts, blocks[0].start
    sections = layout.split_blocks(body)
    issues = [f"line {start + first + 1}: no 'Differentiable:' line: differentiability is measured per operation "
              "(#428; ops.def for Tensor), never written by hand" for label, first, _ in sections
              if label == "Differentiable"]
    found = [(first, body[first].split(":", 1)[1].strip()) for label, first, _ in sections if label == "Guarantee"]
    if not found:
        return issues
    if len(found) > 1:
        issues.append(f"line {start + found[1][0] + 1}: 'Guarantee:' appears once")
    # one of the three values, after Outputs, and not contradicting the Outputs entries
    first, value = found[0]
    labels = [label for label, _, _ in sections]
    if value not in GUARANTEES:
        issues.append(f"line {start + first + 1}: 'Guarantee: {value}' is one of 'exact', 'outer' (the result "
                      "contains the true set) or 'inner' (it lies in it)")
    if "Outputs" not in labels or labels.index("Outputs") > labels.index("Guarantee") or any(
            label in ("Syntax", "Inputs") for label in labels[labels.index("Guarantee"):]):
        issues.append(f"line {start + first + 1}: 'Guarantee:' follows Outputs, before 'See also'")
    outputs = " ".join(text for _, text, _ in entries(body, sections, "Outputs"))
    if value == "exact" and ENCLOSURE_WORDS.search(outputs):
        issues.append(f"line {start + first + 1}: 'Guarantee: exact', but an output is described as an "
                      "enclosure: an enclosure is 'outer', never 'exact'")
    if value == "outer" and SUBSET_WORDS.search(outputs):
        issues.append(f"line {start + first + 1}: 'Guarantee: outer', but an output is described as a subset")
    return issues


def guarantee_counts():
    """{value: number of files} of the library files with a 'Guarantee:' line, and the files with a
    'CORA:' tag that have none yet (the candidates)."""
    counts, candidates = collections.Counter(), 0
    for path in library_files():
        if not path.startswith("src/") or not path.endswith(".cpp"):
            continue
        lines = read_lines(path)
        value = next((line.split(":", 1)[1].strip() for line in lines[:80] if line.startswith("// Guarantee:")), None)
        if value:
            counts[value] += 1
        elif any(line.startswith("// CORA: ") for line in lines[:80]):
            candidates += 1
    return counts, candidates


# The wording of an interval -----------------------------------------------------------------------

# folders that are exempt until their texts are rewritten
WORDING_EXEMPT = ("src/dynamics/", "include/cora/dynamics/")

# a box where the shape is meant stays: the unit box of the factors, the box generators of a reduction
BOX_WORD = re.compile(r"(?<![`\w])(?<!unit )boxe?s?\b(?![`]| generators?)", re.I)

INTERVAL_TYPE = re.compile(r"^(?:const\s+)?(?:std::optional<\s*)?(?:const\s+)?(?:cora::sets::)?Interval\s*[&>]*\s*&?$")

INTERVAL_RETURN = re.compile(r"^\s*(?:\[\[nodiscard\]\]\s*)?(?:static\s+|inline\s+|virtual\s+)*(?:const\s+)?"
                             r"(?:cora::sets::|sets::)?Interval\s*&?\s+(?:\w+::)*[\w~]+\s*\(")


def interval_wording(path, lines):
    """An object of the class Interval is an interval, never a box: the entry of an input or output of that
    type, and the `///` comment of a function that returns one, do not say 'box'. A box stays the shape in
    another representation (Zonotope::box, the box generators of a reduction, the unit box of the factors)."""
    if path.startswith(WORDING_EXEMPT):
        return []
    issues = []
    # the entries of the inputs and outputs of the type Interval
    blocks = layout.read_header(lines, "doc" if path.endswith(".py") else "//")
    found = declarations(path, lines) if blocks else None
    if found is not None:
        body, start = blocks[0].texts, blocks[0].start
        sections = layout.split_blocks(body)
        overloads, returns = found
        names = {p[0] for params in overloads for p in params if INTERVAL_TYPE.match(type_of(p))}
        wanted = [("Inputs", n) for n in names]
        if returns and all(INTERVAL_TYPE.match(r.strip()) or r.strip() == "Interval" for r in returns):
            wanted += [("Outputs", None)]
        for label, name in wanted:
            for k, text, _ in entries(body, sections, label):
                if " - " not in text or (name is not None and text.split(" - ")[0] != name):
                    continue
                if BOX_WORD.search(text.split(" - ", 1)[1]):
                    issues.append(f"line {start + k + 1}: an Interval is an interval, not a box: the entry "
                                  f"'{text.split(' - ')[0]}' says box")
    # the `///` comment above a function that returns an Interval
    if path.endswith((".h", ".cpp")):
        first = None
        for i, line in enumerate(lines):
            if line.lstrip().startswith("///") and not line.lstrip().startswith("///<"):
                first = i if first is None else first
                continue
            if first is not None and INTERVAL_RETURN.match(line):
                issues += [f"line {j + 1}: an Interval is an interval, not a box: this comment is on a function "
                           "that returns one" for j in range(first, i) if BOX_WORD.search(lines[j])]
            if not line.lstrip().startswith("///"):
                first = None
    return issues


def type_of(param):
    """The type text of a parameter (name, has default, type text), without its name."""
    base = re.sub(r"\s*=.*", "", param[2])
    return re.sub(r"\s+", " ", re.sub(rf"\b{re.escape(param[0])}\b\s*$", "", base).strip())


# A class and its header ---------------------------------------------------------------------------

PAIR_FOLDERS = ("sets", "dynamics")


def pair_of(path):
    """The class header or constructor file that belongs to this one, or None."""
    m = re.match(r"^(include/cora|src)/((?:%s)/(\w+))/\3\.(h|cpp)$" % "|".join(PAIR_FOLDERS), path)
    if not m or f"include/cora/{m.group(2)}/{m.group(3)}.h" in layout.ABSTRACT_BASES:
        return None
    other = f"src/{m.group(2)}/{m.group(3)}.cpp" if m.group(4) == "h" else f"include/cora/{m.group(2)}/{m.group(3)}.h"
    return other if os.path.isfile(os.path.join(ROOT, other)) else None


def equation(body):
    """The defining equation of a class: the line below the first one, with an empty line above and below."""
    if len(body) > 3 and body[1] == "" and body[2].startswith(" " * layout.CONTENT_INDENT) \
            and body[2].strip() and body[3] == "":
        return body[2].strip()
    return None


def is_abstract_header(path, lines):
    """Whether a header declares one class that has a pure virtual function (it cannot be constructed)."""
    if not path.endswith(".h"):
        return False
    code = syntax_forms.blank_comments("\n".join(lines))
    one_class = len(re.findall(r"(?m)^(?:class|struct)\s+\w+[^;]*\{", code)) == 1
    # a pure virtual function: `= 0;` after a parameter list, not an initializer such as `int n = 0;`
    return one_class and bool(re.search(r"\)\s*(?:const\s*)?(?:noexcept\s*)?=\s*0\s*;", code))


def check_class_pair(path, lines, body, sections, issues):
    """A class header and its constructor file have the same Syntax, Inputs, Outputs and defining equation;
    an abstract class has no Syntax; a set or a system states its equation on a line of its own."""
    # an abstract class cannot be constructed
    if is_abstract_header(path, lines):
        if any(label == "Syntax" for label, _, _ in sections):
            issues.append("an abstract class has no Syntax: each operation's Syntax is in the operation's own file")
        return
    other = pair_of(path)
    if not other:
        return
    # the equation, on a line of its own
    if equation(body) is None:
        issues.append("the defining equation of the class stands on a line of its own below the first line, "
                      f"indented by {layout.CONTENT_INDENT} spaces, with an empty line above and below")
    # the other file of the pair
    with open(os.path.join(ROOT, other), encoding="utf-8") as handle:
        blocks = layout.read_header(handle.read().split("\n"), "//")
    if not blocks:
        return
    other_body = blocks[0].texts
    other_sections = layout.split_blocks(other_body)
    if equation(body) != equation(other_body):
        issues.append(f"the defining equation differs from the one of {other}: both say the same")
    # the three sections
    for name in ("Syntax", "Inputs", "Outputs"):
        if section_text(body, sections, name) != section_text(other_body, other_sections, name):
            issues.append(f"'{name}' differs from the one of {other}: the class header and its constructor file "
                          "have the same Syntax, Inputs and Outputs")


def section_text(body, sections, name):
    """The lines of a section of a docstring, or None when it has none."""
    for label, first, last in sections:
        if label == name:
            return [line.rstrip() for line in body[first + 1:last + 1]]
    return None


# The list -----------------------------------------------------------------------------------------

def library_files():
    """The files of the tree that the rules cover, sorted."""
    found = []
    for base in ("src", "include"):
        for root, _, names in os.walk(os.path.join(ROOT, base)):
            found += [os.path.relpath(os.path.join(root, n), ROOT) for n in names]
    return sorted(p for p in found if applies(p))


def read_lines(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as handle:
        return handle.read().split("\n")


def write_list(paths):
    with open(LIST_FILE, "w", encoding="utf-8") as handle:
        handle.write("".join(p + "\n" for p in sorted(paths)))


def main(argv):
    if "--guarantees" in argv:
        counts, candidates = guarantee_counts()
        for value in GUARANTEES:
            print(f"{counts[value]:5d}  Guarantee: {value}")
        print(f"{sum(counts.values()):5d}  files with a guarantee; {candidates} files with a CORA tag have none yet")
        return 0
    if "--init" in argv:
        # the files that break a rule
        write_list([p for p in library_files() if file_issues(p, read_lines(p))])
    elif "--shrink" in argv:
        # the listed files that still break one, and exist
        write_list([p for p in unconverted() if applies(p) and os.path.isfile(os.path.join(ROOT, p))
                    and file_issues(p, read_lines(p))])
    # the files per class folder: src/<group>/<class>, include/cora/<group>/<class>
    count = collections.Counter("/".join(p.split("/")[:4 if p.startswith("include/") else 3]) for p in unconverted())
    for folder, n in sorted(count.items()):
        print(f"{n:5d}  {folder}")
    print(f"{sum(count.values()):5d}  files not converted yet")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

# ----------------------------------------  END OF CODE  ----------------------------------------- #
