"""convert_docstring_layout - move the file headers to the docstring layout of issue #380, without changing text

Rewrites the header of every tracked C++, Python, shell, CMake and .def file. The docstring keeps the
name line and the description; Syntax, Inputs, Outputs and the other sections stand on their own
lines with the content indented below, an empty line separates the sections, and `See also` stays
on one line. The author block follows the docstring after an empty line, the CORA block (CORA authors,
CORA, CORA.cpp only, PROPERTY, ORACLE) follows the author block, and BEGIN CODE comes before the
includes and imports. A standalone comment block of the old header (a test's `Property:` paragraph)
joins the description. The words of the header do not change: the script compares them before and after.

Syntax:
          python scripts/ci/convert_docstring_layout.py [--check] [FILE ...]

Inputs:
          FILE - the files to convert (default: every tracked file with such a header)

Outputs:
          the converted files, rewritten in place, and a line per file that was skipped and why

Options:
          --check lists what would change and writes nothing; --source REV reads the old text of
          each file from the git revision REV (to redo a conversion from the committed files)

Exit code:
          0 if every file converted or was in the layout already, 1 if one was skipped

See also: scripts/ci/layout.py, scripts/ci/convert_python_layout.py, docs/CONTRIBUTING.md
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
import layout  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", help="read the old text of each file from this git revision")
    args = parser.parse_args(argv)
    skipped = 0
    # one file at a time; a file that cannot be converted is reported and left as it is
    for path in args.files or tracked():
        with open(path, encoding="utf-8", newline="") as handle:
            current = handle.read()
        old = current if not args.source else git_show(args.source, path)
        try:
            new = convert(path, old)
        except Skip as why:
            print(f"{path}: skipped: {why}")
            skipped += 1
            continue
        if new != current:
            print(f"{path}: converted")
            if not args.check:
                with open(path, "w", encoding="utf-8", newline="") as handle:
                    handle.write(new)
    return 1 if skipped else 0


def git_show(revision, path):
    """The text of the file at a git revision."""
    out = subprocess.run(["git", "show", f"{revision}:{path}"], capture_output=True, check=True)
    return out.stdout.decode("utf-8")


def convert(path, text):
    """The text of the file with its header in the new layout (the same text if it is in it already)."""
    style = layout.style_of(path)
    if style is None:
        return text
    lines = text.split("\n")
    sign = "//" if style == "//" else "#"
    lang = "cpp" if style == "//" else "py"
    blocks = layout.read_header(lines, style)
    at = layout.marker_lines(lines, lang)
    if not blocks:
        raise Skip("no header")
    if len(at["BEGIN"]) != 1:
        raise Skip("no single BEGIN CODE marker")
    begin, end = at["BEGIN"][0], blocks[-1].end
    if end > begin:
        raise Skip("the header runs into BEGIN CODE")
    # the docstring, the author block and the tags, wherever the old header kept them
    doc, author, tags, extras = collect(blocks)
    out = [lines[0]] if style == "#" and lines[0].startswith("#!") else []
    doc_lines = normalize(doc, extras)
    # the docstring: in Python between quotes, else a comment block
    if style == "doc":
        out += ['"""' + doc_lines[0]] + doc_lines[1:] + ['"""']
    else:
        out += [comment(sign, t) for t in doc_lines]
    # the author block below it, then the CORA block (CORA authors first)
    if author:
        out += [""] + [comment(sign, t) for t in author]
    if tags:
        flat = [t for item in sorted(tags, key=lambda item: not item[0].startswith("CORA authors:")) for t in item]
        out += [""] + [comment(sign, t) for t in flat]
    # the code: `#pragma once` stays above BEGIN CODE, the includes and imports move below it
    pre = lines[end:begin]
    # `#pragma once` is the one line that stays above BEGIN CODE
    pragma = [x for x in pre if x == "#pragma once"]
    pre = trim([x for x in pre if x != "#pragma once"])
    out += [""] + (["#pragma once", ""] if pragma else []) + [lines[begin], ""]
    if pre:
        out += pre + ([""] * (2 if style == "doc" else 1))
    code = trim_start(lines[begin + 1:])
    out += join_doc_gaps(code) if style == "//" else code
    # two empty lines stand above the MAIN marker, as before
    if layout.marker("MAIN", lang) in out:
        at_main = out.index(layout.marker("MAIN", lang))
        above = at_main
        while above and not out[above - 1].strip():
            above -= 1
        out[above:at_main] = ["", ""]
    new = "\n".join(out)
    verify(path, text, new, style)
    return new


class Skip(Exception):
    """A file that the converter leaves alone."""


def tracked():
    # every tracked file whose header has this layout
    names = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    return [n for n in names if n and layout.style_of(n) and os.path.exists(n)]


def comment(sign, text):
    return (sign + " " + text).rstrip() if text.strip() else sign


def trim(lines):
    return trim_start(trim_start(lines)[::-1])[::-1]


def trim_start(lines):
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    return lines[i:]


AUTHOR = re.compile(r"^(Authors|Written|Last update|Reviewed):")


def collect(blocks):
    """(docstring lines, author lines, tag items, extra paragraphs) of the header blocks."""
    doc, author, tags, extras = None, [], [], []
    # per block: author fields (with the continuation of Reviewed) and tags (with theirs) are taken out
    for index, block in enumerate(blocks):
        texts, rest, i = block.texts, [], 0
        while i < len(texts):
            t = texts[i]
            if AUTHOR.match(t):
                author.append(t.rstrip())
                i += 1
                while i < len(texts) and texts[i].startswith(" " * 15) and texts[i].strip():
                    author.append(texts[i].rstrip())
                    i += 1
            elif layout.TAG_START.match(t):
                item = [t.rstrip()]
                i += 1
                while i < len(texts) and texts[i].startswith("  ") and texts[i].strip():
                    item.append(texts[i].rstrip())
                    i += 1
                tags.append(item)
            else:
                rest.append(t.rstrip())
                i += 1
        # the first block is the docstring, a later block with text is an extra paragraph
        if index == 0:
            doc = trim(rest)
        elif trim(rest):
            extras.append(trim(rest))
    return doc, author, tags, extras


def normalize(doc, extras):
    """The docstring lines: name, description, then the sections, each separated by an empty line."""
    name, rest = doc[0], squeeze(trim(doc[1:]))
    # the description ends where the first section label stands
    start = next((i for i, x in enumerate(rest) if section_label(x) in layout.SECTION_STARTS), len(rest))
    description = trim(rest[:start])
    blocks, prose = sections(rest[start:])
    # the paragraphs among the sections and the extra comment blocks join the description
    for paragraph in prose + extras:
        description += [""] + paragraph if description else paragraph
    out = [name] + ([""] + description if description else [])
    for block in blocks:
        out += [""] + block
    return out


def join_doc_gaps(lines):
    """The lines without an empty line between a `///` doc comment and the declaration below it (#400): taking
    a `// CORA:` tag out of the code left one, and the comment no longer stood on the declaration."""
    out = []
    for i, x in enumerate(lines):
        if not x.strip() and out and out[-1].lstrip().startswith("///") and not out[-1].lstrip().startswith("///<"):
            below = next((y for y in lines[i:] if y.strip()), "//")
            if not below.lstrip().startswith(("//", "}", "#")):
                continue
        out.append(x)
    return out


def squeeze(lines):
    """The lines with every run of empty lines (left where a tag was taken out) shortened to one."""
    return [x for i, x in enumerate(lines) if x.strip() or i == 0 or lines[i - 1].strip()]


def section_label(line):
    m = layout.LABEL.match(line) if line and not line.startswith(" ") else None
    return m.group(1) if m else None


def sections(lines):
    """(the lines of each section, the prose paragraphs found among them). A section is the label
    line, then the content indented by CONTENT_INDENT; a paragraph that starts after an empty line
    without indentation (or without a label above) is prose and moves into the description."""
    items, prose, blank, para = [], [], True, None
    # a label that an older line wrap left in the middle of a line starts its own line
    glued = re.compile(r"(?<=\S) (Syntax|Inputs|Outputs|See also):(\s)")
    lines = [part for x in lines for part in glued.sub(r"\n\1:\2", x).split("\n")]
    # a label line opens a section, an indented line or one directly under it belongs to it
    for line in lines:
        if not line.strip():
            blank, para = True, None
            continue
        label = section_label(line)
        if label:
            value = line[len(label) + 1:]
            items.append([label, value.strip(), len(line) - len(line[len(label) + 1:].lstrip()), []])
            para = None
        elif para is not None:
            para.append(line.rstrip())
        elif not line.startswith(" ") and (blank or not items):
            para = [line.rstrip()]
            prose.append(para)
        else:
            items[-1][3].append(line)
        blank = False
    out = []
    # each section as lines: See also and References keep their line, the others get the label alone
    for label, value, column, rest in items:
        if label == "See also":
            out.append([f"See also: {value}".rstrip()] + [" " * layout.CONTENT_INDENT + x.strip() for x in rest])
        elif label == layout.REFERENCES:
            out.append([f"References: {value}".rstrip()] + [x.rstrip() for x in rest])
        elif value:
            body = [x[min(column, len(x) - len(x.lstrip())):].rstrip() for x in rest]
            pad = " " * layout.CONTENT_INDENT
            out.append([f"{label}:", pad + value] + [pad + x for x in body])
        else:
            keep = min(len(x) - len(x.lstrip()) for x in rest) if rest else 0
            out.append([f"{label}:"] + [" " * layout.CONTENT_INDENT + x[keep:].rstrip() for x in rest])
    return out, prose


def words(lines):
    return sorted(w for x in lines for w in x.replace('"""', " ").split() if w not in ("//", "#"))


def verify(path, old, new, style):
    """The header has the same words and the code the same lines, before and after."""
    a, b = old.split("\n"), new.split("\n")
    # the words of the header before and after, then the code lines (apart from empty ones)
    ha, hb = layout.read_header(a, style), layout.read_header(b, style)
    if words([t for blk in ha for t in blk.texts]) != words([t for blk in hb for t in blk.texts]):
        raise Skip("the words of the header changed")
    code = [sorted(x for x in lines[blocks[-1].end:] if x.strip()) for lines, blocks in ((a, ha), (b, hb))]
    if code[0] != code[1]:
        raise Skip("the code changed")


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
