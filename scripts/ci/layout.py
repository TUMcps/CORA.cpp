"""layout - the file layout of CORA.cpp: docstring, author block, markers, comment limits

Every C++ and Python file has the layout of the library files: a docstring that starts with the
file's name, the CORA tags, the includes or imports, then the code between marker lines. This module
reads that layout (shared by the conventions test and the layout converter) and checks it.

Syntax:
          issues = check_file(rel_path, lines)       the problems of one file, as messages
          body, start = read_doc(lines, "cpp")        the docstring lines without comment signs

Outputs:
          the messages, each saying what to do; an empty list for a file in the layout

See also: tests/global/test_coding_conventions.py, tests/global/test_layout.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       06-November-2026
# Last update:   11-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import ast
import io
import os
import re
import tokenize

import docstring_rules
import syntax_forms


# The folders that hold several classes, one file each (the layers of a network; its subfolders only group them).
MULTI_CLASS_FOLDERS = ("src/nn/layer/",)


def constructor_class(path, root=None):
    """The class whose constructors a source file holds, or None: in a folder of MULTI_CLASS_FOLDERS the .cpp named as
    the class (relu.cpp: ReLU, declared as class or struct in relu.h); docs/architecture.md states the rule. It is
    checked like zonotope.cpp, never as a free function of that name."""
    parts = path.replace(os.sep, "/").split("/")
    if not path.endswith(".cpp") or not path.startswith(MULTI_CLASS_FOLDERS) or "private" in parts:
        return None
    stem = os.path.splitext(parts[-1])[0]
    header = os.path.join(root or syntax_forms.ROOT, "include", "cora", *parts[1:-1], stem + ".h")
    code = syntax_forms.blank_comments(syntax_forms.read(header))
    return next((m.group(1) for m in re.finditer(r"\b(?:class|struct)\s+(\w+)[^;{]*\{", code)
                 if m.group(1).lower() == stem.replace("_", "")), None)


def language(path):
    """'cpp' for .cpp and .h files, 'py' for .py files, else None."""
    return {".cpp": "cpp", ".h": "cpp", ".py": "py"}.get(os.path.splitext(path)[1])


def waived(lines, rule):
    """The 0-based lines that a comment waives from `rule`: `NOLINT(rule): reason` its own line,
    `NOLINTNEXTLINE(rule): reason` the next, `NOLINTBEGIN(rule): reason` to `NOLINTEND(rule)`
    the lines between (the clang-tidy forms; a waiver without a reason waives nothing)."""
    out, begin = set(), None
    for i, line in enumerate(lines):
        for kind, rules, reason in re.findall(r"NOLINT(NEXTLINE|BEGIN|END)?\(([^)]*)\)(:\s*\S)?", line):
            if rule not in [r.strip() for r in rules.split(",")]:
                continue
            if kind == "END" and begin is not None:
                out.update(range(begin, i + 1))
                begin = None
            elif kind == "BEGIN" and reason:
                begin = i
            elif kind == "NEXTLINE" and reason:
                out.add(i + 1)
            elif not kind and reason:
                out.add(i)
    if begin is not None:
        out.update(range(begin, len(lines)))
    return out


def marker(name, lang="cpp"):
    """The marker line of BEGIN, AUXILIARY, MAIN or END, in the comment style of the language."""
    line = {"BEGIN": BEGIN_MARKER, "AUXILIARY": AUX_MARKER, "MAIN": MAIN_MARKER, "END": END_MARKER}[name]
    if lang == "cpp":
        return line
    return ("# =" + line[3:-3] + "= #") if name == "MAIN" else ("# -" + line[3:-3] + "- #")


def field_line(label, value, lang="cpp"):
    """One line of the author block: the label, then the value in column 15."""
    sign = "// " if lang == "cpp" else ""
    return sign + (label + ":").ljust(FIELD_COLUMN if label != "CORA authors" else 14) + value


def parse_date(text):
    """The (day, month number, year) of DD-Month-YYYY, or None when it is not such a date."""
    m = DATE.match(text.strip())
    if not m:
        return None
    day, year = int(m.group(1)), int(m.group(3))
    return (year, MONTHS.index(m.group(2)) + 1, day) if 1 <= day <= 31 else None


def style_of(path):
    """The comment style of a file's header: '//' (C++, .def), 'doc' (Python: a docstring, then
    # blocks), '#' (shell, CMake), or None for any other file."""
    ext = os.path.splitext(path)[1]
    if ext in (".cpp", ".h", ".def"):
        return "//"
    if ext == ".py":
        return "doc"
    return "#" if other_sign(path) == "#" else None


class Block:
    """A comment block at the top of a file: file lines [start, end), the lines without the comment
    sign (`texts`), and the number of empty lines above it (`gap`)."""

    def __init__(self, start, end, texts, gap):
        self.start, self.end, self.texts, self.gap = start, end, texts, gap


def header_comment(line, sign):
    """Whether the line is a header comment line: starts with the sign, is no doc comment (///), and no marker."""
    if not line.startswith(sign) or (sign == "//" and line.startswith("///")):
        return False
    return not any(line == marker(n, "cpp" if sign == "//" else "py") for n in ("BEGIN", "AUXILIARY", "MAIN", "END"))


def read_header(lines, style):
    """The comment blocks at the top of the file (the docstring first, then the author and CORA
    blocks), each after an empty line. A block directly above code belongs to the code, and so does
    everything from a marker line on."""
    blocks, i, n = [], 0, len(lines)
    if style == "#" and lines and lines[0].startswith("#!"):
        i = 1
    if style == "doc":
        if not lines or not lines[0].startswith('"""'):
            return blocks
        first = lines[0][3:]
        texts = [first[:first.index('"""')] if '"""' in first else first]
        i = 1
        while '"""' not in first and i < n and '"""' not in lines[i]:
            texts.append(lines[i])
            i += 1
        if '"""' not in first and i < n:
            before = lines[i][:lines[i].index('"""')]
            texts += [before] if before.strip() else []
            i += 1
        blocks.append(Block(0, i, texts, 0))
        sign = "#"
    else:
        sign = style
    # the comment blocks that follow, each after empty lines
    while i < n:
        gap = 0
        while i < n and not lines[i].strip():
            gap, i = gap + 1, i + 1
        if i >= n or not header_comment(lines[i], sign):
            break
        j = i
        while j < n and header_comment(lines[j], sign):
            j += 1
        if blocks and j < n and lines[j].strip():
            break
        cut = len(sign) + 1
        blocks.append(Block(i, j, [x[cut:] if x.startswith(sign + " ") else x[len(sign):] for x in lines[i:j]], gap))
        i = j
    return blocks


def read_doc(lines, lang):
    """The docstring at the top of a file: (body, start), the lines without comment signs and the
    0-based file line of the first one; ([], 0) when there is none."""
    blocks = read_header(lines, "//" if lang == "cpp" else "doc")
    return (blocks[0].texts, blocks[0].start) if blocks else ([], 0)


def scan(lines, lang):
    """Per line: (code text with strings and comments blanked, kind of its comment): 'line' for
    // and #, 'doc' for /// and docstrings, None for a line without a comment."""
    if lang == "py":
        return scan_python(lines)
    text = "\n".join(lines)
    out, kinds, i, n, line_no = [], [None] * len(lines), 0, len(text), 0
    while i < n:
        c = text[i]
        if c == "\n":
            line_no += 1
            out.append(c)
            i += 1
        elif text.startswith("//", i) or text.startswith("/*", i):
            line_comment = text[i + 1] == "/"
            end = text.find("\n" if line_comment else "*/", i + 2)
            end = n if end < 0 else (end if line_comment else end + 2)
            segment = text[i:end]
            for k in range(segment.count("\n") + 1):
                kinds[line_no + k] = "doc" if segment.startswith(("///", "/**")) else "line"
            out.append(re.sub(r"[^\n]", " ", segment))
            line_no += segment.count("\n")
            i = end
        # a string literal is blanked, apart from its quotes
        elif c == '"' or (c == "'" and not (i > 0 and text[i - 1].isalnum())):
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(c + " " * max(0, min(j, n) - i - 1) + (c if j < n else ""))
            i = j + 1
        else:
            out.append(c)
            i += 1
    return list(zip("".join(out).split("\n"), kinds, strict=True))


def scan_python(lines):
    """The same for Python: a # comment is 'line'; a string that is a statement of its own (a
    docstring) is 'doc'."""
    code = list(lines)
    kinds = [None] * len(lines)
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO("\n".join(lines) + "\n").readline))
    except (tokenize.TokenError, IndentationError):
        return [(line, None) for line in lines]
    previous = None
    for tok in tokens:
        first, last = tok.start[0] - 1, tok.end[0] - 1
        if tok.type == tokenize.COMMENT:
            kinds[first] = "line"
            code[first] = code[first][:tok.start[1]]
        elif tok.type == tokenize.STRING and (previous is None or previous.type in (
                tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.NL)):
            for k in range(first, last + 1):
                kinds[k], code[k] = "doc", ""
        if tok.type not in (tokenize.NL, tokenize.COMMENT):
            previous = tok
    return list(zip(code, kinds, strict=True))


def marker_lines(lines, lang):
    """{name: [line indices]} of the four marker lines."""
    return {name: [i for i, line in enumerate(lines) if line == marker(name, lang)]
            for name in ("BEGIN", "AUXILIARY", "MAIN", "END")}


# ---------------------------------------------------------------------------- the docstring

def split_blocks(body):
    """The blocks of a docstring body after its first line: [(label or None, first, last)], label
    None for prose. A block is a 'Label:' line and the indented lines that continue it."""
    blocks, current = [], None
    for k, line in enumerate(body):
        m = LABEL.match(line) if line and not line.startswith(" ") else None
        if k == 0:
            continue
        if m:
            current = [m.group(1), k, k]
            blocks.append(current)
        elif (line.startswith("    ") or (current and current[0] == REFERENCES and line.startswith("   "))) \
                and current:
            current[2] = k
        elif line.strip() and current and current[0] is None:
            current[2] = k
        elif line.strip():
            current = [None, k, k]
            blocks.append(current)
        else:
            current = None
    return [tuple(b) for b in blocks]


def check_entries(body, blocks, issues, base):
    """Syntax, Inputs and Outputs take one line per entry (the lines under the label), See also
    one line after its label."""
    entry = re.compile(r"^\S.*? - \S|^-$|^-\s")
    for label, first, last in blocks:
        if label not in ENTRY_LABELS:
            continue
        if label == "See also":
            if any(not body[k].startswith(" " * CONTENT_INDENT) for k in range(first + 1, last + 1)):
                issues.append(f"line {base + first + 2}: a long 'See also' continues on lines indented by "
                              f"{CONTENT_INDENT} spaces")
            continue
        head = body[first + 1].strip() if last > first else ""
        for k in range(first + 1, last + 1):
            text = body[k].strip()
            if label == "Syntax":
                # a form too long for a line continues on a line indented deeper (a line that ends in `;` is a form)
                bad = k > first + 1 and not re.search(r"[(=\[]", text) and text.split()[:1] != head.split()[:1] \
                    and not text.endswith(";") and not body[k].startswith(" " * (CONTENT_INDENT + 1))
            else:
                # an entry too long for a line continues on a line indented deeper
                bad = k > first + 1 and not entry.match(text) and not body[k].startswith(" " * (CONTENT_INDENT + 1))
            if bad:
                issues.append(f"line {base + k + 1}: '{label}' takes one line per entry; a continued "
                              "line belongs in the description or in a comment of the code")
            elif label in ("Inputs", "Outputs") and re.search(r"[;.]\s+[A-Za-z_]\w*(?:, [A-Za-z_]\w*)* - [a-z]", text):
                issues.append(f"line {base + k + 1}: two entries on one line; one line per "
                              f"{label.lower()[:-1]}put")


def check_spacing(body, blocks, issues, base):
    """From the first section on, each label but 'See also' stands on its own line with its content
    indented below it, and an empty line separates the sections; never two empty lines in a row.
    A long 'See also' list continues on lines indented like the content."""
    for k in range(1, len(body)):
        if not body[k].strip() and not body[k - 1].strip():
            issues.append(f"line {base + k + 1}: two empty lines in a row in the docstring")
            break
    # the sections: the label alone, the content indented, an empty line above
    sections = [b for b in blocks if b[0] in SECTION_STARTS]
    if not sections:
        return
    for label, first, last in [b for b in blocks if b[1] >= sections[0][1]]:
        if label is None:
            issues.append(f"line {base + first + 1}: text between the sections; the description comes "
                          "above Syntax, a continued entry belongs in a comment of the code")
            continue
        if first and body[first - 1].strip():
            issues.append(f"line {base + first + 1}: an empty line separates '{label}:' from the "
                          "section above")
        if label in ("See also", REFERENCES, GUARANTEE):
            continue
        if LABEL.match(body[first]).group(2):
            issues.append(f"line {base + first + 1}: '{label}:' stands on its own line, its content "
                          f"starts on the next line, indented by {CONTENT_INDENT} spaces")
        elif any(not body[k].startswith(" " * CONTENT_INDENT) for k in range(first + 1, last + 1)):
            issues.append(f"line {base + first + 2}: the content of '{label}:' is indented by "
                          f"{CONTENT_INDENT} spaces")


def check_references(body, blocks, issues, base):
    """The 'References:' block: after 'See also', numbered [1], [2], ... as in CORA, each entry of
    at most MAX_REFERENCE_LINES lines, the continuation lines aligned under the entry's text; or
    'References: none (reason)' where nothing of CORA's list can be cited."""
    # at most one block, after the entry blocks
    found = [b for b in blocks if b[0] == REFERENCES]
    if not found:
        return
    if len(found) > 1:
        issues.append("'References:' appears once")
    label, first, last = found[0]
    later = [b[0] for b in blocks if b[1] > first]
    if any(name in ENTRY_LABELS or name == "Syntax" for name in later):
        issues.append(f"line {base + first + 1}: 'References:' comes after 'See also' (after Syntax, "
                      "Inputs and Outputs where there is none)")
    value = body[first][len(REFERENCES) + 1:].strip()
    if value:
        if last > first or not NO_REFERENCES.match(value):
            issues.append(f"line {base + first + 1}: 'References:' is a line of its own above the "
                          "entries, or 'References: none (reason)' without entries")
        return
    # the entries: each starts '   [n] ' and may continue on up to two aligned lines
    count, size = 0, 0
    for k in range(first + 1, last + 1):
        entry = REFERENCE_ENTRY.match(body[k])
        if entry:
            count += 1
            size = 1
            if int(entry.group(1)) != count:
                issues.append(f"line {base + k + 1}: the references are numbered [1], [2], ... in order")
        elif body[k].startswith("       ") and body[k].strip() and count:
            size += 1
        else:
            issues.append(f"line {base + k + 1}: an entry reads '   [n] text', its continuation is "
                          "indented under the text")
            continue
        # the entry grew past its limit
        if size > MAX_REFERENCE_LINES:
            issues.append(f"line {base + k + 1}: a reference takes at most {MAX_REFERENCE_LINES} lines: "
                          "authors, title, venue and year")
    if not count:
        issues.append(f"line {base + first + 1}: 'References:' has no entries; write 'References: none "
                      "(reason)' if none can be cited")


def cora_cites_papers(tags):
    """Whether one of the CORA files named in the tag lines has references (cora_references.txt)."""
    try:
        with open(CORA_REFERENCES) as handle:
            cited = {line.strip() for line in handle if line.strip()}
    except OSError:
        return False
    return any(m and m.group(1) in cited for m in (re.match(r"^(?:#|//)? ?CORA: (\S+\.m)\b", t) for t in tags))


def check_cora_references(path, body, tags, issues):
    """A library file (src/, include/) whose CORA original cites papers cites them too."""
    if not path.replace(os.sep, "/").startswith(("src/", "include/")):
        return
    if cora_cites_papers(tags) and not any(line.startswith(REFERENCES + ":") for line in body):
        issues.append("the CORA file cites papers: add 'References:' after 'See also' with the "
                      "ones you can confirm (the original paper, never a thesis), or "
                      "'References: none (reason)'")


def check_author_block(texts, base, issues, lang="cpp"):
    """The author block: Authors, Written, Last update, Reviewed, one field per line, the values from
    column 15 (a further entry on a line of its own, indented to the value)."""
    wanted = ["Authors", "Written", "Last update", "Reviewed"]
    fields, current = {}, None
    for k, text in enumerate(texts):
        label = next((w for w in wanted if text.startswith(w + ":")), None)
        if label:
            expected = field_line(label, "", "py")
            if not text.startswith(expected):
                issues.append(f"line {base + k + 1}: the author block reads '{expected.rstrip()}' and then "
                              f"the value, aligned to column {FIELD_COLUMN}")
                return
            fields[label] = [text[len(expected):].strip()]
            current = label
        elif current and text.startswith(" " * FIELD_COLUMN) and text.strip():
            fields[current].append(text.strip())
        else:
            issues.append(f"line {base + k + 1}: the author block holds only the fields {', '.join(wanted)}")
            return
    # every field is there, in this order
    if list(fields) != wanted:
        issues.append("the author block has the fields " + ", ".join(f"'{w}:'" for w in wanted) + ", in this order")
        return
    check_author_values(fields, base, issues)


def check_author_values(values, base, issues):
    """Authors are models (or people), Written and Last update are dates, Reviewed is by humans."""
    for who in [w.strip() for w in values["Authors"][0].split(",")]:
        if not (MODEL.match(who) or PERSON.match(who)):
            issues.append(f"'Authors:' lists the models that wrote the file, comma-separated, each "
                          f"'Claude <Opus|Sonnet|Fable|Haiku> <version>', not '{who}'")
    written, updated = values["Written"][0], values["Last update"][0]
    if not parse_date(written):
        issues.append(f"'Written:' is a DD-Month-YYYY date, not '{written}'")
    if updated != "---" and not parse_date(updated):
        issues.append(f"'Last update:' is a DD-Month-YYYY date or '---', not '{updated}'")
    elif updated != "---" and parse_date(written) and parse_date(updated) < parse_date(written):
        issues.append("'Last update:' is earlier than 'Written:'")
    reviews = values["Reviewed"]
    if reviews != ["---"]:
        for text in reviews:
            m = REVIEW.match(text)
            if not m or not parse_date(m.group(1)):
                issues.append(f"'Reviewed:' is '---' or lines 'DD-Month-YYYY (Name)', not '{text}'")
            elif m.group(2).startswith("Claude"):
                issues.append(f"'Reviewed:' records human reviews; '{m.group(2)}' is a model")


def is_per_function_file(path):
    """basic.cpp and operators.cpp of a class: each function has its banner and its author block."""
    p = path.replace(os.sep, "/")
    return p.startswith("src/") and os.path.basename(p) in PER_FUNCTION_FILES


def check_docstring(path, lines, style, issues):
    """The docstring (name line, prose limit, sections with their labels on their own lines), the
    author block below it and the CORA block below that, each after an empty line."""
    blocks = read_header(lines, style)
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem == "__init__":  # a package is named by its folder
        stem = os.path.basename(os.path.dirname(path))
    if not blocks:
        issues.append("no docstring at the top" + (' (""")' if style == "doc" else ""))
        return
    body, start = blocks[0].texts, blocks[0].start
    if not re.match(rf"^{re.escape(stem)} - \S", body[0]):
        issues.append(f"the docstring should start with '{stem} - <what the file is>'")
    if len(body) > 1 and body[1].strip():
        issues.append("an empty line should follow the first docstring line")
    if body[-1].strip() == "" and len(body) > 1:
        issues.append("the docstring ends with its last line, without an empty line")
    # the sections and the description
    inner = split_blocks(body)
    starts = [b[1] for b in inner if b[0] in SECTION_STARTS]
    region = starts[0] if starts else len(body)
    prose = sum(last - first + 1 for label, first, last in inner if first < region and label not in
                ENTRY_LABELS + TAG_LABELS + AUTHOR_LABELS + (REFERENCES,))
    if prose > MAX_DESCRIPTION:
        issues.append(f"the description is {prose} lines of prose, at most {MAX_DESCRIPTION}: say less, "
                      "or put the detail into a comment of the code")
    check_entries(body, inner, issues, start)
    check_spacing(body, inner, issues, start)
    check_references(body, inner, issues, start)
    for label, first, _ in inner:
        if label in TAG_LABELS + AUTHOR_LABELS:
            issues.append(f"line {start + first + 1}: '{label}:' belongs below the docstring, in the author "
                          "block or the CORA block")
    # the author block, then the CORA block
    rest, tags = list(blocks[1:]), []
    author = rest.pop(0) if rest and rest[0].texts[0].startswith("Authors:") else None
    if rest and re.match(TAG_START, rest[0].texts[0]):
        tags = rest.pop(0)
    # basic.cpp and operators.cpp have no author block in their docstring
    per_function = is_per_function_file(path) and style == "//"
    if per_function and author:
        issues.append("the docstring of basic.cpp and operators.cpp has no author block; each function has its own")
    elif not per_function and author is None:
        issues.append("the author block (Authors, Written, Last update, Reviewed) should follow the docstring "
                      "after an empty line")
    if author is not None:
        check_author_block(author.texts, author.start, issues)
    if rest:
        issues.append(f"line {rest[0].start + 1}: a comment block under the header; the text belongs into "
                      "the docstring, the CORA tags into the CORA block")
    for block in [b for b in (author, tags) if b]:
        if block.gap != 1:
            issues.append(f"line {block.start + 1}: one empty line separates the docstring, the author "
                          "block and the CORA block")
    check_tags(tags.texts if tags else [], tags.start if tags else 0, issues)
    check_cora_references(path, body, tags.texts if tags else [], issues)


def check_tags(texts, base, issues):
    """The CORA block: 'CORA authors:' first when a CORA file is named, then the tags, each of at most
    three lines."""
    items = []
    for k, text in enumerate(texts):
        if re.match(TAG_START, text):
            items.append([text, k, k])
        elif items and text.startswith("  "):
            items[-1][2] = k
        else:
            issues.append(f"line {base + k + 1}: the CORA block holds only the tags CORA authors, CORA, "
                          "CORALean, CORA.cpp only, CORA.cpp, PROPERTY and ORACLE")
            return
    # 'CORA authors' stands first where a CORA file is named
    names = [t.split(":")[0] for t, _, _ in items]
    cora = any(re.match(r"^CORA: \S+\.m\b", t) for t, _, _ in items)
    if cora and names[0] != "CORA authors":
        issues.append("a file that names a CORA file lists 'CORA authors:' first in the CORA block (the "
                      "Authors: of the CORA file)")
    if not cora and "CORA authors" in names:
        issues.append("'CORA authors:' belongs to a file that names a CORA file with 'CORA: <path>.m'")
    if names.count("CORA authors") > 1:
        issues.append("'CORA authors:' appears once")
    for _, first, last in items:
        if last - first >= 3:
            issues.append(f"line {base + first + 1}: a tag takes at most three lines")


# ------------------------------------------------------------------------------ the markers

def code_above_begin(lines, lang, begin):
    """The first line above BEGIN CODE that is neither docstring nor comment (nor `#pragma once`)."""
    if lang == "cpp":
        for i, line in enumerate(lines[:begin]):
            if line.strip() and not line.startswith("//") and line != "#pragma once":
                return i
        return None
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return None
    for node in tree.body[1:] if tree.body and is_docstring(tree.body[0]) else tree.body:
        if node.lineno > begin:
            break
        return node.lineno - 1
    return None


def preprocessor_lines(lines):
    """The 0-based lines of preprocessor directives (and their continuation lines), `using` and
    `extern` lines, which belong to the includes at the top of the code."""
    found, continued = set(), False
    for i, line in enumerate(lines):
        if continued or INCLUDE_LIKE.match(line):
            found.add(i)
            continued = line.rstrip().endswith("\\")
    return found


def import_lines(lines):
    """The 0-based lines of the top-level import statements of a Python file."""
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return set()
    return {k for node in tree.body if is_import_statement(node) for k in range(node.lineno - 1, node.end_lineno)}


def is_docstring(node):
    return isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) \
        and isinstance(node.value.value, str)


def is_import_statement(node):
    """An import, or a try/if whose branches only import, assign constants or raise."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return True
    if isinstance(node, (ast.Try, ast.If)):
        parts = list(node.body) + list(getattr(node, "orelse", [])) + [
            s for h in getattr(node, "handlers", []) for s in h.body]
        return all(is_import_statement(s) or isinstance(s, (ast.Pass, ast.Raise)) for s in parts)
    return False


def check_markers(path, lines, lang, issues):
    """BEGIN CODE ... END OF CODE around the code; AUXILIARY above MAIN iff there is auxiliary
    code; MAIN (not in a header) above the operation, the test cases or `main`."""
    at = marker_lines(lines, lang)
    is_header = path.endswith(".h")
    needs_main = lang == "cpp" and not is_header  # Python has no MAIN marker
    required = ["BEGIN", "END"] + (["MAIN"] if needs_main else [])
    for name in required:
        if len(at[name]) != 1:
            issues.append(f"exactly one {name} marker line is expected: {marker(name, lang)}")
    for name in ("AUXILIARY", "MAIN"):
        if len(at[name]) > 1 or (name == "MAIN" and not needs_main and at[name]):
            issues.append(f"unexpected {name} marker line(s)")
    if any(len(at[name]) != 1 for name in required):
        return
    begin, end = at["BEGIN"][0], at["END"][0]
    aux = at["AUXILIARY"][0] if at["AUXILIARY"] else None
    main = at["MAIN"][0] if at["MAIN"] else None
    order = [x for x in (begin, aux, main, end) if x is not None]
    if order != sorted(order):
        issues.append("the markers should be in the order BEGIN CODE, "
                      + ("AUXILIARY, END OF CODE" if lang == "py" else "AUXILIARY, MAIN, END OF CODE"))
    if any(line.strip() for line in lines[end + 1:]):
        issues.append("nothing but empty lines should follow END OF CODE")
    # only imports and declarations may precede BEGIN CODE
    bad = code_above_begin(lines, lang, begin)
    if bad is not None:
        issues.append(f"line {bad + 1}: code above BEGIN CODE; only the docstring, the author and CORA "
                      "blocks (and `#pragma once`) belong there; the includes and imports come below it")
    if main is not None and not (main > 2 and lines[main - 1] == "" and lines[main - 2] == ""
                                 and lines[main - 3] != ""):
        issues.append("the MAIN marker line should have exactly two empty lines above it")
    for i in [begin, end] + [x for x in (aux, main) if x is not None]:
        if (i > 0 and lines[i - 1] != "") or (i + 1 < len(lines) and lines[i + 1] != ""):
            issues.append("a marker line should have an empty line above and below")
            break
    check_auxiliary(lines, lang, begin, aux, main, end, issues)
    if lang == "py":
        check_python_markers(lines, begin, aux, end, issues)
    elif main is not None and not is_header:
        check_main_position(lines, lang, main, begin, end, issues)


def check_auxiliary(lines, lang, begin, aux, main, end, issues):
    """AUXILIARY is the first marker after the includes (and the using lines and namespace openings
    under BEGIN CODE), and exists iff code lies between them and MAIN."""
    if lang == "py":
        return  # check_python_markers
    stop = main if main is not None else end
    code = scan(lines, lang)
    skip = preprocessor_lines(lines)
    inner = [i for i in range(begin + 1, stop) if code[i][0].strip() and i not in skip and lines[i] not in
             (marker("AUXILIARY", lang),) and not re.match(r"^namespace [\w:]+ \{$", lines[i])]
    if main is None:
        if aux is not None:
            issues.append("an AUXILIARY marker needs a MAIN marker below it; remove it")
        return
    if inner and aux is None:
        issues.append(f"line {inner[0] + 1}: code above MAIN is auxiliary and needs the AUXILIARY marker "
                      f"line above it, under the includes: {marker('AUXILIARY', lang)}")
    elif aux is not None and not inner:
        issues.append("an AUXILIARY marker without auxiliary code; remove it")
    elif aux is not None and inner and inner[0] < aux:
        issues.append(f"line {inner[0] + 1}: the AUXILIARY marker comes before the auxiliary code")


def check_python_markers(lines, begin, aux, end, issues):
    """Python follows CORA's order: BEGIN CODE, the imports, the operation or the test cases, then
    AUXILIARY with the helpers, then END OF CODE. AUXILIARY needs code below it, and two empty lines
    above it; the code under BEGIN CODE is not a helper block."""
    if lines[begin + 1:begin + 2] != [""] or not lines[begin + 2:begin + 3] or not lines[begin + 2].strip():
        issues.append("the code starts one empty line under BEGIN CODE")
    if aux is None:
        return
    if not has_code(lines, aux + 1, end):
        issues.append("an AUXILIARY marker without auxiliary code; remove it")
    if not (aux > 2 and lines[aux - 1] == "" and lines[aux - 2] == "" and lines[aux - 3] != ""):
        issues.append("the AUXILIARY marker line should have exactly two empty lines above it")
    if not has_code(lines, begin + 1, aux, import_lines(lines)):
        issues.append("AUXILIARY comes after the imports: the operation or the test cases go above it, "
                      "the helpers below it")


def has_code(lines, first, last, skip=()):
    """Whether lines[first:last] hold a line that is not empty, not a comment and not in `skip`."""
    return any(line.strip() and not line.lstrip().startswith("#") and first + k not in skip
               for k, line in enumerate(lines[first:last]))


def is_example(path):
    """Whether a file is an example: under examples/, except the scripts of VNN-COMP (examples/vnncomp/),
    which are tools and follow the rules of scripts/."""
    path = path.replace(os.sep, "/")
    return path.startswith("examples/") and not path.startswith("examples/vnncomp/")


def check_imports(path, lines, issues):
    """Examples and docs import the names of their modules (README.md, "Imports"); tests, scripts, the
    library and the VNN-COMP scripts write `import cora`, so that `cora.plotting.plot` stays apart from
    matplotlib's `plot`."""
    top = [line for line in lines if not line.startswith((" ", "\t"))]
    if is_example(path):
        if any(re.match(r"import cora\b", line) for line in top):
            issues.append("an example writes `from cora import <names>` and `from cora.<module> import <names>`, "
                          "not `import cora`")
    elif any(re.match(r"from cora import\b", line) for line in top):
        issues.append("tests, scripts and library code write `import cora`, not `from cora import`")


def check_main_position(lines, lang, main, begin, end, issues):
    """C++: MAIN stands right above what the file offers: `int main` or the test cases."""
    code = scan(lines, lang)
    after = next((i for i in range(main + 1, end) if lines[i].strip() and not lines[i].startswith("//")), None)
    if after is None:
        issues.append("nothing follows the MAIN marker")
        return
    below = [i for i in range(main + 1, end) if code[i][0].strip()]
    main_def = next((i for i in below if re.match(r"\s*int\s+main\s*\(", code[i][0])), None)
    if main_def is not None and below[0] != main_def:
        issues.append(f"line {below[0] + 1}: the code between MAIN and `int main` is auxiliary; it "
                      "belongs above MAIN, under AUXILIARY")
    elif main_def is None and any(code[i][0].startswith("namespace {") for i in below):
        issues.append("an anonymous namespace is auxiliary code: it belongs between AUXILIARY and MAIN")


# ------------------------------------------------------------------- comments in the code

def check_comments(lines, lang, issues, begin, end, runs=True):
    """At least one comment per MAX_CODE_RUN lines of code (not in the bindings, whose binders have no comments but
    their dividers), and a block comment is one line."""
    code = scan(lines, lang)
    run, start, block = 0, 0, []
    # the includes and imports are no code to comment; a function's banner and author block are no block comment
    skip = preprocessor_lines(lines) if lang == "cpp" else import_lines(lines)
    # the comments among the includes (a section of cora.h) are no block comments
    opening = next((i for i in range(begin + 1, end) if code[i][0].strip() and i not in skip), end)
    for i in range(begin + 1, end):
        text, kind = code[i]
        if i in skip:
            block = []
            continue
        if kind == "line" and not text.strip() and i > opening and not SECTION.match(lines[i]) \
                and not BANNER.match(lines[i]) and not FIELD_COMMENT.match(lines[i]):
            block.append(i)
        else:
            if len(block) > 1:
                issues.append(f"line {block[0] + 1}: a block comment of {len(block)} lines; say it in one "
                              "line, or move it into the docstring of the file")
            block = []
        # a comment resets the run of code lines
        if kind:
            run = 0
        elif text.strip() and not CLOSER.match(text) and runs:
            start = i if run == 0 else start
            run += 1
            if run == MAX_CODE_RUN + 1:
                issues.append(f"line {start + 1}: more than {MAX_CODE_RUN} lines of code without a "
                              "comment; add a line saying what the next step does")


def check_function_docs(lines, lang, issues):
    """A doc comment ahead of a function is at most MAX_DOC_LINES lines, and no empty line separates it
    from the declaration."""
    if lang == "cpp":
        # a doc comment (not `///<`) above an empty line above code: the empty line is wrong
        for i in range(len(lines) - 1):
            doc = lines[i].lstrip().startswith("///") and not lines[i].lstrip().startswith("///<")
            # the next line of code (not a comment, not a closing brace) below the empty line
            if doc and not lines[i + 1].strip():
                below = next((x for x in lines[i + 1:] if x.strip()), "//")
                if not below.lstrip().startswith(("//", "}", "#")):
                    issues.append(f"line {i + 1}: an empty line between a doc comment and its declaration: "
                                  "remove it, the comment belongs to the declaration below")
        # a run of doc lines is short
        run = 0
        for i, line in enumerate(lines + [""]):
            if line.strip().startswith("///"):
                run += 1
            else:
                if run > MAX_DOC_LINES:
                    issues.append(f"line {i - run + 1}: a doc comment of {run} lines, at most {MAX_DOC_LINES}: "
                                  "move the explanation into the docstring of the file or a comment")
                run = 0
        return
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body \
                and is_docstring(node.body[0]):
            doc = node.body[0]
            size = doc.end_lineno - doc.lineno + 1
            # the docstring of a function, class or method is short
            if size > MAX_DOC_LINES:
                issues.append(f"line {doc.lineno}: a docstring of {size} lines ahead of {node.name}, at most "
                              f"{MAX_DOC_LINES}: move the explanation into the docstring of the file or a comment")


# ------------------------------------------------------------ shell, CMake and .def files

# Shell, CMake and .def files: docstring, BEGIN/END markers, a comment per 20 lines of code (not in .def)


def other_sign(path):
    """The comment sign of a shell, CMake or .def file, or None for any other file."""
    name, ext = os.path.basename(path), os.path.splitext(path)[1]
    if name == "CMakeLists.txt" or ext in (".sh", ".cmake"):
        return "#"
    return "//" if ext == ".def" else None


def check_other_file(path, lines):
    """The problems of a shell, CMake or .def file: the library layout less AUXILIARY, MAIN, the
    function docs and the block comment limit (a build flag needs a few lines); a .def table needs no comments."""
    sign, issues = other_sign(path), []
    start = 1 if lines and lines[0].startswith("#!") else 0
    check_docstring(path, lines, sign, issues)
    lang = "cpp" if sign == "//" else "py"
    # exactly one BEGIN CODE and one END OF CODE line, in the comment style of the file
    at = marker_lines(lines, lang)
    for name in ("BEGIN", "END"):
        if len(at[name]) != 1:
            issues.append(f"exactly one {name} marker line is expected: {marker(name, lang)}")
    if len(at["BEGIN"]) != 1 or len(at["END"]) != 1:
        return issues
    begin, end = at["BEGIN"][0], at["END"][0]
    # BEGIN above END, nothing after END, only the docstring above BEGIN
    if begin > end or any(line.strip() for line in lines[end + 1:]):
        issues.append("BEGIN CODE comes first, END OF CODE last; nothing but empty lines follows it")
    elif any(line.strip() and not line.startswith(sign) for line in lines[start:begin]):
        issues.append("code above BEGIN CODE: only the docstring belongs there")
    for i in (begin, end):
        if (i > 0 and lines[i - 1] != "") or (i + 1 < len(lines) and lines[i + 1] != ""):
            issues.append("a marker line should have an empty line above and below")
            break
    # a comment resets the run of code lines; a run over the limit is reported once
    run = 0
    for i in range(begin + 1, end if sign == "#" else begin):
        if lines[i].lstrip().startswith(sign):
            run = 0
        elif lines[i].strip():
            run += 1
            if run == MAX_CODE_RUN + 1:
                issues.append(f"line {i - MAX_CODE_RUN + 1}: more than {MAX_CODE_RUN} lines of code "
                              "without a comment; add a line saying what the next step does")
    check_sections(lines, None, issues)
    return issues


def function_sections(lines):
    """[(banner line, first line after the banner, end line)] of the functions below MAIN in a
    basic.cpp or operators.cpp: one section per banner, up to the next banner or the closing of the namespace."""
    at = marker_lines(lines, "cpp")
    if not at["MAIN"] or not at["END"]:
        return []
    banners = [i for i in range(at["MAIN"][0] + 1, at["END"][0]) if BANNER.match(lines[i])]
    out = []
    for k, i in enumerate(banners):
        stop = banners[k + 1] if k + 1 < len(banners) else at["END"][0]
        while stop > i and (not lines[stop - 1].strip() or lines[stop - 1].startswith("} // namespace")):
            stop -= 1
        out.append((i, i + 1, stop))
    return out


def check_function_blocks(path, lines, issues):
    """Below MAIN every function of a basic.cpp or operators.cpp has its banner, its author block (its
    own review stamp) and an empty line, then its code; two empty lines separate the functions."""
    at = marker_lines(lines, "cpp")
    sections = function_sections(lines)
    if not sections:
        issues.append("a basic.cpp or operators.cpp has a banner line per function under MAIN: " + banner("name"))
        return
    first = next((i for i in range(at["MAIN"][0] + 1, at["END"][0]) if lines[i].strip()), None)
    if first != sections[0][0]:
        issues.append(f"line {first + 1}: the first function under MAIN starts with its banner line")
    # each function: its banner, its author block and one definition
    code = scan(lines, "cpp")
    for k, (head, begin, stop) in enumerate(sections):
        name = BANNER.match(lines[head]).group(1)
        if os.path.basename(path) == "operators.cpp" and not name.startswith("operator"):
            issues.append(f"line {head + 1}: {name} is no operator: operators.cpp holds the operators of the class")
        if lines[head] != banner(name):
            issues.append(f"line {head + 1}: the banner reads {banner(name)}")
        texts = [x[3:] for x in lines[begin:begin + 4]]
        problems = []
        check_author_block(texts, begin, problems)
        issues += [f"{name}: {x}" for x in problems]
        if lines[begin + 4:begin + 5] != [""]:
            issues.append(f"line {begin + 5}: an empty line follows the author block of {name}")
        # its own comment stands between the author block and the code, so that hover shows it (#384)
        if not lines[begin + 5:begin + 6] or not lines[begin + 5].startswith("//"):
            issues.append(f"line {begin + 6}: {name} has no comment of its own between its author block and its code: "
                          "write one short sentence of what it does (an editor shows it on hover)")
        # the code under the banner: one definition, small
        body = [i for i in range(begin + 5, stop) if code[i][0].strip()]
        defs = [i for i in body if not lines[i].startswith((" ", "\t", "}", "#", "namespace")) and "(" in code[i][0]]
        if len(defs) != 1:
            issues.append(f"line {head + 1}: {name} has {len(defs)} function definitions under its banner, "
                          "one is expected")
        if k and not (lines[head - 1] == "" and lines[head - 2] == "" and lines[head - 3] != ""):
            issues.append(f"line {head + 1}: two empty lines stand above the banner of {name}")
        statements = small_statements("\n".join(code[i][0] for i in body))
        if statements > BASIC_MAX_STATEMENTS:
            issues.append(f"line {head + 1}: {name} is no small function (at most {BASIC_MAX_STATEMENTS} "
                          "statements): it gets its own file, named as the function")


def small_statements(code):
    """The statements of a function body: its semicolons, a `for` header counted once, a loop or a
    branch as one more (the code has its comments and strings blanked)."""
    loops = len(re.findall(r"\b(?:for|while|if|switch)\s*\(", code))
    return code.count(";") - 2 * len(re.findall(r"\bfor\s*\(", code)) + loops


# the files outside the step rules: one request or reply per function, one kernel per function
STEPS_EXEMPT = ("src/global/oracle/", "src/global/backend/")


def is_steps_file(path):
    """Whether the main functions of the file have the statement limit and the numbered steps: a file of
    src/, private/ included, but not the bindings, the oracle's translation and the tensor backends, and
    not basic.cpp or operators.cpp (which have a stricter limit of their own)."""
    return (path.startswith("src/") and path.endswith(".cpp") and "/python/" not in path
            and not path.startswith(STEPS_EXEMPT) and not is_per_function_file(path))


# the private files that do not follow the step rules yet: the list may only shrink (#445)
STEPS_LIST = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                          "scripts", "ci", "steps_unconverted.txt")


def steps_unconverted():
    """The files that are exempt from the step rules until they are converted (the list may only shrink)."""
    try:
        with open(STEPS_LIST, encoding="utf-8") as handle:
            return {line.strip() for line in handle if line.strip()}
    except OSError:
        return set()


def one_line_body(text):
    """Whether a code line ends its function with a body written on it: `... ) { ... }`."""
    text = text.rstrip()
    return text.endswith("}") and "{" in text and text.count("{") == text.count("}")


def main_functions(lines):
    """[(name, first line, signature line, body lines)] of the functions defined under MAIN: a
    definition starts at the left margin and its body ends at the next closing brace there. The
    lines are 0-based; the name is as written (`Zonotope::reduce`), the body without its braces."""
    at = marker_lines(lines, "cpp")
    if len(at["MAIN"]) != 1 or len(at["END"]) != 1:
        return []
    code, out, i = scan(lines, "cpp"), [], at["MAIN"][0] + 1
    while i < at["END"][0]:
        text = code[i][0]
        if not text.strip() or text[0] in " \t}#" or text.startswith(("namespace", "extern", "using")):
            i += 1
            continue
        # the signature runs to the line that ends with the opening brace
        j = i
        while j < at["END"][0] and not code[j][0].rstrip().endswith(("{", ";")) and not one_line_body(code[j][0]):
            j += 1
        if j >= at["END"][0] or code[j][0].rstrip().endswith(";"):
            i = j + 1
            continue
        # a body on one line `{ ... }` ends there and has no lines of its own
        end = j if one_line_body(code[j][0]) else next(
            (k for k in range(j + 1, at["END"][0]) if lines[k].startswith("}")), None)
        if end is None:
            break
        signature = " ".join(code[k][0].strip() for k in range(i, j + 1))
        found = re.search(r"((?:[~\w]+::)*(?:operator\s*[^\s(]+|~?\w+))\s*\(", signature)
        if found and not re.match(r"(?:struct|class|enum|union)\b", signature):
            out.append((found.group(1), i, j, list(range(j + 1, end)) if end > j else []))
        i = end + 1
    return out


def without_input_checks(code, body):
    """The body lines without the input checks: the guard, and every `if (checks.on())` statement
    (the one under the guard and a late check)."""
    kept, k = [], 0
    while k < len(body):
        text = code[body[k]][0]
        if not (GUARD_LINE.match(text) or text.lstrip().startswith("if (checks.on())")):
            kept.append(body[k])
            k += 1
            continue
        depth = 0
        while k < len(body):
            text = code[body[k]][0]
            depth += text.count("{") + text.count("(") - text.count("}") - text.count(")")
            k += 1
            if depth <= 0 and text.rstrip().endswith((";", "}", "checks;")):
                break
    return kept


def step_count(lines, body):
    """The statements of a main function by `small_statements`, its input-check block left out."""
    code = scan(lines, "cpp")
    return small_statements("\n".join(code[i][0] for i in without_input_checks(code, body)))


STEP = re.compile(r"^(\s*)// (\d+)(?:\.([a-z])|\.) ")


def step_issues(lines, body):
    """The problems of the numbered step comments of one function: the numbers run 1, 2, ..., the
    letters of a step run a, b, ... inside a step."""
    issues, number, letter = [], 0, None
    # the numbers: 1, 2, ... and the letters a, b, ... of a step
    for i in body:
        m = STEP.match(lines[i])
        if not m or len(m.group(1)) != 4:
            continue
        n, sub = int(m.group(2)), m.group(3)
        # a new number, the next letter of this step, or the first letter of the next one
        if sub is None:
            ok, expect = n == number + 1, f"{number + 1}."
            number, letter = n, None
        elif n == number and (ord(sub) == ord(letter or "a") + (letter is not None)):
            ok, expect = True, ""
            letter = sub
        elif n == number + 1 and sub == "a":
            ok, expect = True, ""
            number, letter = n, "a"
        else:
            ok, expect = False, f"{number + 1}.a or {number}.{chr(ord(letter or 'a') + (letter is not None))}"
        if not ok:
            issues.append(f"line {i + 1}: the step numbers run 1, 2, ... with the letters a, b, ... inside a step; "
                          f"expected {expect}: run scripts/ci/main_steps.py --fix")
    return issues


# a statement that is a loop or a branch: it stands alone under its comment
COMPOUND = re.compile(r"(?:for|while|if|switch|do|try)\b|else\b|\{")

# the statements one numbered comment covers: up to the next numbered comment or empty line (#445)
MAX_GROUP = 3


def top_steps(lines, body):
    """The statements of a main function at its own indent, the input checks left out: [(start line,
    first code line)]."""
    found = []
    for start, _, code in units(lines, body[0], body[-1] + 1, 4) if body else []:
        if code and not code.startswith(("InputChecks checks", "Validation checks", "if (checks.on())")):
            found.append((start, code))
    return found


def groups(lines, body):
    """The steps of a main function as groups [(start line, first code line)]: a numbered comment above a
    statement opens a group, and the statements right below it (no empty line, no numbered comment) join
    it up to MAX_GROUP, a loop or a branch always alone. The statements of no group are the uncommented."""
    out, current, orphans = [], None, []
    for start, code in top_steps(lines, body):
        compound = bool(COMPOUND.match(code))
        if STEP.match(lines[start]):
            current = [(start, code)]
            out.append(current)
            if compound:
                current = None
        elif current and not compound and len(current) < MAX_GROUP and lines[start - 1].strip():
            current.append((start, code))
        else:
            current = None
            orphans.append(start)
    return out, orphans


def uncommented_steps(lines, body):
    """The first lines of the steps of a main function that no numbered comment covers (see `groups`): every
    statement at the function's indent is a step (`return` too); the input checks are not steps."""
    return groups(lines, body)[1]


def nested_steps(lines, body):
    """[(line, the number and letter the comment should carry, or None for none)] of the numbered comments
    inside the loops and branches of a main function: they carry the number of the enclosing step and
    run a, b, ... in their body; the comment of a body that has only one takes none."""
    out, number, bodies = [], 0, {}  # bodies: indent -> the entries of `out` in the body at that indent
    for i in list(body) + [None]:
        text = lines[i] if i is not None else "x"
        if not text.strip():
            continue
        indent = len(text) - len(text.lstrip()) if i is not None else 0
        # a line at a shallower indent ends the bodies below it; a body of one comment takes no letter
        for key in [k for k in bodies if k > indent]:
            entries = bodies.pop(key)
            if len(entries) == 1:
                out[entries[0]][1] = None
        m = STEP.match(text) if i is not None else None
        if not m:
            continue
        if indent == 4:
            number = int(m.group(2))
        elif indent > 4:
            entries = bodies.setdefault(indent, [])
            entries.append(len(out))
            out.append([i, f"{number}.{chr(ord('a') + len(entries) - 1)}"])
    return [tuple(x) for x in out]


def nested_issues(lines, body):
    """The numbered comments inside loops and branches that do not read as nested_steps says."""
    issues = []
    for i, want in nested_steps(lines, body):
        m = STEP.match(lines[i])
        have = m.group(2) + ("." + m.group(3) if m.group(3) else "")
        if want is None:
            issues.append(f"line {i + 1}: a loop or branch body with one idea takes no step number: "
                          "run scripts/ci/main_steps.py --fix")
        elif have != want:
            issues.append(f"line {i + 1}: the steps of a loop or branch body carry the number of the enclosing "
                          f"step and run a, b, ...; expected {want}: run scripts/ci/main_steps.py --fix")
    return issues


def check_step_comments(functions, lines, issues):
    """Every step of a main function (one statement) has a numbered comment above it."""
    for _, _, _, body in functions:
        issues += [f"line {i + 1}: every statement of a main function is a step with a numbered comment above "
                   "it ('// n. what it does'), or one of at most 3 statements right below such a comment "
                   "(no loop or branch, no empty line); keep the algorithm visible, helpers only for real "
                   "sub-steps"
                   for i in uncommented_steps(lines, body)]


def main_step_issues(lines):
    """The problems of the main functions of a file under the step rules, whether it is listed or not."""
    issues, skip, functions = [], waived(lines, "length"), main_functions(lines)
    check_step_comments(functions, lines, issues)
    for name, first, sig, body in functions:
        issues += step_issues(lines, body)
        issues += nested_issues(lines, body)
        if any(i in skip for i in range(first - 1, sig + 1)):
            continue
        # the statements of the body against the limit
        count = step_count(lines, body)
        if count > MAIN_MAX_STATEMENTS:
            issues.append(f"line {first + 1}: {name} has {count} statements, at most {MAIN_MAX_STATEMENTS}: "
                          "move its steps into aux_ helpers (// NOLINT(length): reason waives a tight loop)")
    return issues


def check_main_steps(path, lines, issues):
    """A main function has at most MAIN_MAX_STATEMENTS statements (input checks left out): the steps
    go into aux_ helpers; `NOLINT(length): reason` waives one. Every step has a numbered comment. A file on
    scripts/ci/steps_unconverted.txt is exempt while it breaks a rule, and leaves the list once it follows them."""
    if not is_steps_file(path):
        return
    found = main_step_issues(lines)
    if path in steps_unconverted():
        if not found:
            issues.append("the file follows the step rules: remove it from scripts/ci/steps_unconverted.txt "
                          "(python3 scripts/ci/main_steps.py --shrink)")
        return
    issues += found


def banner(name):
    """The banner line of a function of basic.cpp or operators.cpp, 98 characters, the name centered."""
    fill = 98 - 10 - len(name)
    return "// " + "=" * ((fill + 1) // 2) + f"  {name}  " + "=" * (fill // 2) + " //"


def units(lines, first, stop, indent):
    """The statements between lines first and stop at the given indent: (start, end, first code
    line); a comment above a statement belongs to it."""
    found = []
    for k in range(first, stop):
        line = lines[k]
        if not line.strip():
            continue
        depth = len(line) - len(line.lstrip())
        comment = line.lstrip().startswith("//")
        if depth != indent or re.match(r"\s*([})\]]|else\b|case\b|default:)", line):
            if found:
                found[-1][1] = k
        elif found and found[-1][2] is None:
            found[-1][1] = k
            if not comment:
                found[-1][2] = line.strip()
        else:
            found.append([k, k, None if comment else line.strip()])
    return [(a, b, c or "") for a, b, c in found]


def late_checks(lines):
    """The lines of the input checks that do not follow their guard: every `if (checks.on())` line whose
    previous code line is not `InputChecks checks;`."""
    found = []
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("if (checks.on())"):
            continue
        j = i - 1
        while j >= 0 and not lines[j].strip():
            j -= 1
        if j < 0 or not GUARD_LINE.match(lines[j]):
            found.append(i)
    return found


def check_late_checks(lines, issues):
    """The input checks are one call right under the guard; a check that needs a derived value computes
    it itself."""
    issues += [f"line {i + 1}: a late input check: check all inputs in the one call under the guard "
               "(compute what the check needs there)" for i in late_checks(lines)]


def check_input_checks(lines, issues):
    """A function with input checks has no inline checks: `// check inputs`, then `InputChecks checks;`, then
    one `if (checks.on()) aux_check_...(...);` (or a `validate_<what>` call, or `a.validate()`) or an empty
    line; `checks.on()` stands only in such a call line (a late check has a call of its own)."""
    code = scan(lines, "cpp")
    for i, line in enumerate(lines):
        if line.rstrip().endswith("checks; " + CHECKS_OPEN) or line.strip() == CHECKS_END:
            issues.append(f"line {i + 1}: input checks have no markers: the checks are in an aux_check_ helper")
        guard = GUARD_LINE.match(line)
        if not guard:
            continue

        # the comment above the guard, then what follows it
        indent = guard.group(1)
        if lines[i - 1] != indent + CHECKS_COMMENT:
            issues.append(f"line {i + 1}: the guard stands under the line '{CHECKS_COMMENT}'")
        stop = next((k for k in range(i + 1, len(lines))
                     if lines[k].lstrip().startswith("}") and len(lines[k]) - len(lines[k].lstrip()) < len(indent)),
                    len(lines))
        # the line under the guard is a call or empty
        if not (lines[i + 1] == "" or CHECK_CALL.match(lines[i + 1].lstrip())):
            issues.append(f"line {i + 2}: the guard is followed by 'if (checks.on()) aux_check_...(...);' "
                          "(or an empty line, if every check needs an intermediate result)")
        # checks.on() stands in such calls only
        for k in range(i + 1, stop):
            if re.search(r"\bchecks\.on\(\)", code[k][0]) and not CHECK_CALL.match(lines[k].lstrip()):
                issues.append(f"line {k + 1}: checks.on() stands in the call of a check helper only: "
                              "'if (checks.on()) aux_check_<what>(...);'")


def section_gaps(lines, lang):
    """The section lines with the empty lines they should have: [(line index, empty lines above
    wanted or None, found above, found below)]; see docs/CONTRIBUTING.md for the rule and its exceptions."""
    # `lang` is 'cpp', 'py' or None (a file without a comment scan: shell, CMake, .def)
    code = scan(lines, lang) if lang else [(line, "line" if SECTION.match(line) else None) for line in lines]
    out = []
    # only a comment is a section line, not a line of a string
    for i, line in enumerate(lines):
        if not SECTION.match(line) or code[i][1] != "line":
            continue
        # count the empty lines above and below the section line
        above = 0
        while i - above - 1 >= 0 and not lines[i - above - 1].strip():
            above += 1
        below = 0
        while i + below + 1 < len(lines) and not lines[i + below + 1].strip():
            below += 1
        # the line above decides which exception applies
        previous = i - above - 1
        if previous < 0:
            want = 0
        else:
            # a marker or a banner keeps its spacing; a block start has none; a section line one
            before, text = lines[previous], code[previous][0].rstrip()
            if before in MARKERS or BANNER.match(before) or FIELD_COMMENT.match(before):
                want = None
            elif text.endswith(("{", ":")) and not before.lstrip().startswith(("//", "#")):
                want = 0
            elif SECTION.match(before):
                want = 1  # a section line right below another: the empty line below that one
            else:
                want = 2
        # and the section line is recorded with what it has and what it should have
        out.append((i, want, above, below))
    return out


def check_sections(lines, lang, issues):
    """A section line has two empty lines above and one below (see section_gaps)."""
    for i, want, above, below in section_gaps(lines, lang):
        # above: two empty lines, or what the exception says; below: exactly one
        if want is not None and above != want:
            words = {0: "no empty line above it (it opens a block)",
                     1: "one empty line above it (it follows a section line)"}
            what = words.get(want, "two empty lines above it")
            issues.append(f"line {i + 1}: a section line has {what}, not {above}")
        if below != 1 and i + below + 1 < len(lines):
            issues.append(f"line {i + 1}: a section line has exactly one empty line below it, not {below}")


def check_file(path, lines):
    """All layout checks of one C++ or Python file (path relative to the repository)."""
    lang = language(path)
    issues = []
    if lang == "cpp" and not path.startswith("tests/"):  # a test builds guards of its own
        check_input_checks(lines, issues)
        # the oracle's translation and the backends are outside the step rules
        if not path.startswith(STEPS_EXEMPT):
            check_late_checks(lines, issues)
    if lang == "cpp":
        check_main_steps(path, lines, issues)
    # the header, the markers and the layout of the sections
    check_docstring(path, lines, style_of(path), issues)
    check_markers(path, lines, lang, issues)
    if is_per_function_file(path) and lang == "cpp":
        check_function_blocks(path, lines, issues)
    at = marker_lines(lines, lang)
    if len(at["BEGIN"]) == 1 and len(at["END"]) == 1:
        check_comments(lines, lang, issues, at["BEGIN"][0], at["END"][0], runs="/python/bindings/" not in path)
    check_function_docs(lines, lang, issues)
    check_sections(lines, lang, issues)
    if lang == "py":
        check_imports(path, lines, issues)
    if lang == "cpp" and path.endswith(".h"):
        issues.extend(check_header_sections(path, lines))
    if lang == "cpp" and path.endswith(".cpp"):
        issues.extend(check_binding_sections(path, lines))
    issues += check_namespaces(path, lines)
    issues += syntax_forms.check_file(path, lines)
    issues += docstring_rules.check(path, lines)
    return issues


def check_header_sections(path, lines, defs=None):
    """The sections of the header of a set or dynamics class (scripts/ci/header_sections.py): data first, the
    fixed order of the sections, each declaration under the section of its source file, sorted by file name.
    `defs` is {function name: [(file stem, parameter types)]}, read from src/ when None."""
    import header_sections  # imports this module
    return header_sections.check_header(path, lines, defs) if header_sections.is_target(path) else []


def check_binding_sections(path, lines, declared=None):
    """The binders of a binding file (scripts/ci/header_sections.py, #453): no comment but the dividers, no lambda of
    several lines, and for a class the sections of its header. `declared` as header_sections.check_binding."""
    import header_sections  # imports this module
    return header_sections.check_binding(path, lines, declared)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

BEGIN_MARKER = "// ----------------------------------------  BEGIN CODE  ---------------------------------------- //"

END_MARKER = "// ---------------------------------------  END OF CODE  ---------------------------------------- //"

AUX_MARKER = "// ----------------------------------------  AUXILIARY  ----------------------------------------- //"

MAIN_MARKER = "// ===========================================  MAIN  =========================================== //"

MAX_DESCRIPTION = 12  # lines of prose in a docstring at the top of a file

MAX_DOC_LINES = 3  # lines of a docstring ahead of a function

MAIN_MAX_STATEMENTS = 10  # a main function: its steps are in aux_ helpers

BASIC_MAX_STATEMENTS = 5  # a function of basic.cpp and operators.cpp: a few statements

CHECKS_OPEN = "// ---"  # ends the guard line, which opens the block of the input checks
CHECKS_END = "// end of input checks ---"  # closes the block; an empty line follows

GUARD_LINE = re.compile(r"^(\s*)(?:const )?(?:cora::)?(?:detail::)?(?:InputChecks|Validation) checks(?:\(where\))?;$")

CHECKS_COMMENT = "// check inputs"  # stands above the guard

_CALLEE = r"(?:(?:\w+::)*(?:(?:aux|priv)_check\w*|check_\w+|validate_\w+)\(|[\w.]+\.validate\(\);"
_CALLEE += r"|std::visit\(\[\]\(const auto &a\) \{ a\.validate\(\); \}|\{$)"
CHECK_CALL = re.compile(r"if \(checks\.on\(\)\)(?: " + _CALLEE + r")?$|if \(checks\.on\(\)\) " + _CALLEE)

# a statement that checks, one that only prepares a check, and the rest ends the block
CHECKISH = re.compile(r"\bCORA_CHECK\b|\bchecks\.on\(\)|\bchecks\.hand_over\(\)|\bresolve_tol\(checks\b"
                      r"|\b(priv_check_|priv_require_|validate_|check_)\w*\(|\baux_check_inputs\(")
SETUP = re.compile(r"^const\b")



CHECK_USE = re.compile(r"\bCORA_CHECK\b|\bchecks\.(on|hand_over)\(\)|\baux_check_inputs\(")

MAX_CODE_RUN = 20  # lines of code without a comment

# a line of closing brackets only (`}`, `});`) is no code of its own: the braces of every loop and branch (#444)
CLOSER = re.compile(r"^\s*[})\]]+[;,]?\s*$")

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December")

DATE = re.compile(r"^(\d\d)-(" + "|".join(MONTHS) + r")-(\d{4})$")

MODEL = re.compile(r"^Claude (Opus|Sonnet|Fable|Haiku) \d+(\.\d+)?$")

PERSON = re.compile(r"^[A-Z][a-z]+( [A-Z][a-z]+)+$")

REVIEW = re.compile(r"^(\d\d-[A-Za-z]+-\d{4}) \((.+)\)$")

LABEL = re.compile(r"^([A-Z][A-Za-z.]*(?: [A-Za-z.]+){0,3}):(?:\s+(.*))?$")

ENTRY_LABELS = ("Syntax", "Inputs", "Outputs", "See also")  # one line per entry

# the tags of the CORA block, below the author block
TAG_LABELS = ("CORA", "CORALean", "CORA.cpp only", "CORA.cpp", "PROPERTY", "ORACLE")

TAG_START = re.compile(r"^(CORA authors|CORA\.cpp only|CORA\.cpp|CORALean|CORA|PROPERTY|ORACLE):")

SECTION_STARTS = ("Syntax", "Inputs", "Outputs", "Guarantee", "See also", "References")  # the sections begin here
GUARANTEE = "Guarantee"  # 'Guarantee: exact | outer | inner' after Outputs, one line (docstring_rules.py)

CONTENT_INDENT = 10  # the content under a label of the docstring

PER_FUNCTION_FILES = ("basic.cpp", "operators.cpp")  # a banner and an author block per function

AUTHOR_LABELS = ("CORA authors", "Authors", "Written", "Last update", "Reviewed")
REFERENCES = "References"  # papers, after 'See also': numbered entries of at most 3 lines
REFERENCE_ENTRY = re.compile(r"^   \[(\d+)\] \S")
MAX_REFERENCE_LINES = 3  # lines of one entry
NO_REFERENCES = re.compile(r"^none \(\S.*\)$")  # 'References: none (reason)'
CORA_REFERENCES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cora_references.txt")

FIELD_COLUMN = 15  # the author block's values start here, after the comment sign and a blank

BANNER = re.compile(r"^// =+  (\S.*?)  =+ //$")  # the banner of a function in basic.cpp and operators.cpp

FIELD_COMMENT = re.compile(r"^// (Authors|Written|Last update|Reviewed):")

SECTION = re.compile(r"^\s*(//|#) [A-Z][A-Za-z ]+ -{10,}$")

MARKERS = {marker(n, lang) for n in ("BEGIN", "AUXILIARY", "MAIN", "END") for lang in ("cpp", "py")}

INCLUDE_LIKE = re.compile(r"^\s*(#|using\b|extern\b|namespace\s+\w+\s*=)")

# The namespaces (#435): a file's namespace is that of its folder; the sets are cora::sets, ...

# a folder below include/cora/ and src/ -> its namespace after `cora::`, longest prefix first; the rest is cora
MODULE_NAMESPACES = (("sets", "sets"), ("dynamics", "dynamics"),
                     ("nn/rl", "nn::rl"), ("nn", "nn"), ("specification", "specification"),
                     ("global/plot", "plotting"), ("global/expr", "tensor"))

MODULE_NAMES = ("sets", "dynamics", "nn", "specification", "plotting", "tensor")

# The headers of the abstract base classes (#556), which the rules of a concrete class's header leave out.
ABSTRACT_BASES = ("include/cora/sets/cont_set/cont_set.h", "include/cora/dynamics/dynamics/dynamics.h")

# the one file of cora itself that opens cora::tensor: the using-declaration of cora::tensor::Tensor
TENSOR_ALIAS_FILE = "include/cora/global/tensor/tensor.h"

NAMESPACE_OPEN = re.compile(r"^namespace (cora[\w:]*) \{$")

FORWARD_DECLARATION = re.compile(r"^\s*(?:class|struct) \w+;\s*(?://.*)?$|^\s*$|^\s*//")


def module_namespace(path):
    """The namespace of the files of a folder of include/cora/ or src/ ('cora::sets', ..., 'cora'), else None."""
    for prefix in ("include/cora/", "src/"):
        if path.startswith(prefix):
            tail = path[len(prefix):]
            for folder, name in MODULE_NAMESPACES:
                if tail == folder or tail.startswith(folder + "/") or tail.startswith(folder + "."):
                    return "cora::" + name
            return "cora"
    return None


def check_namespaces(path, lines):
    """A file opens the namespace of its folder (or one inside it), apart from blocks that only forward-declare
    the classes of another module; `using namespace` stands in .cpp files only, between the includes and the
    first namespace, AUXILIARY or MAIN (in src/; tests and examples put them beside `using namespace cora;`)."""
    issues = []
    code = [ln.split("//")[0] for ln in lines]
    # a header holds no using-directive, a source holds them above its first namespace
    if path.endswith(".h"):
        for i, line in enumerate(code):
            if re.match(r"\s*using namespace\b", line):
                issues.append(f"line {i + 1}: `using namespace` in a header reaches every file that includes it; "
                              "write the module, as sets::Zonotope")
    elif path.endswith(".cpp") and path.startswith("src/"):
        first = next((i for i, ln in enumerate(lines)
                      if re.match(r"namespace\b", ln) or ln in (AUX_MARKER, MAIN_MARKER)), len(lines))
        for i, line in enumerate(code):
            if re.match(r"using namespace\b", line) and i > first:
                issues.append(f"line {i + 1}: `using namespace` belongs below the includes, above the first "
                              "namespace and the markers")
    home = module_namespace(path)
    if home is None:
        return issues
    # every namespace this file opens belongs to its folder
    for i, line in enumerate(lines):
        m = NAMESPACE_OPEN.match(line)
        if not m:
            continue
        name = m.group(1)
        inside = name == home or name.startswith(home + "::")
        if home == "cora":
            parts = name.split("::")
            inside = name == "cora" or (len(parts) > 1 and parts[1] not in MODULE_NAMES)
        if inside or (path == TENSOR_ALIAS_FILE and name == "cora::tensor"):
            continue
        # the forward declarations of another module stand in a block of their own
        end = next((j for j in range(i + 1, len(lines)) if lines[j].startswith("} // namespace " + name)), None)
        if end is not None and all(FORWARD_DECLARATION.match(ln) for ln in lines[i + 1:end]):
            continue  # `namespace cora::sets { class Zonotope; }`: the forward declarations of another module
        issues.append(f"line {i + 1}: namespace {name} in a file of {home}: a file opens the namespace of its folder")
    return issues

# ----------------------------------------  END OF CODE  ----------------------------------------- #
