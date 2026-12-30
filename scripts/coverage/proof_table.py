"""proof_table - the certificates as the table that the library compiles in: src/global/proof_table.def

The help and the MCP server say which operations are proven (cora::proofs). The library reads nothing
from docs/ when it runs, so coverage.py writes what certificates.json says about the rows as a table of
C++ macros, and `coverage.py --check` fails when the committed table is stale. The table holds the oracle
operations (status, reason, theorems, what a proven one is restricted to), per row the operations it
depends on, the arms that a decision names, the values that the tests run in place of a default, per
source file the rows of its tags and per built-in algorithm the rows of the files that declare and
implement it.

Syntax:
          text = render(root, certificates, decisions, sources)

Inputs:
          root - the repository
          certificates - the dict of docs/coverage/certificates.json
          decisions - certificates-decisions.json: its rows, row_limits, variants, runs and limits
          sources - {source or header file, relative: [row]}, the rows that its tags name

Outputs:
          text - the file src/global/proof_table.def
"""

# Authors:       Claude Sonnet 5.6
# Written:       21-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import re
from pathlib import Path


# where the table is written
TABLE = "src/global/proof_table.def"

# the macros of the table, each empty unless the including file defines it
MACROS = ("PROOF_COMMIT", "PROOF_OP", "PROOF_ROW", "PROOF_VARIANT", "PROOF_RUNS", "PROOF_FILE", "PROOF_ALGORITHM")


# what a user reads for a theorem about exact arithmetic; proof_of.cpp puts it beside the status
EXCEPT_ROUNDING = "except for rounding errors"


def render(root, certificates, decisions, sources):
    """The text of the table."""
    root, excluded = Path(root), decisions.get("rows", {})
    # 1. the rows with their operations; a `rounded` row takes none from its extended certificates
    rows, extended = {}, {}
    for test in certificates.get("tests", {}).values():
        for key, row in test["rows"].items():
            into = extended if row.get("kind", "rounded") != "rounded" else rows
            into.setdefault(key, set()).update(row["ops"])
    rows = {**extended, **rows}
    algorithms = algorithms_of(root, sources)
    named = sorted({k for keys in sources.values() for k in keys} | {k for keys in algorithms.values() for k in keys})
    used_rows = [k for k in named if k in rows or k in excluded]
    used_ops = sorted({o for k in used_rows for o in rows.get(k, ())})
    # 2. the entries, each kind sorted by its key
    guards = [f"#ifndef {m}\n#define {m}(...)\n#endif" for m in MACROS]
    commit = quoted(certificates.get("coralean_commit", "unknown"))
    lines = [HEADER, *guards, "", f"PROOF_COMMIT({commit})", "",
             "// the oracle operations: name, status, reason, theorems, what a proven one is restricted to"]
    for name in used_ops:
        entry = certificates["operations"][name]
        status, reason, restricted = entry["status"], entry.get("note", ""), ""
        if status == "trivial":
            status, reason = "proven", f"nothing to prove: {reason}"
        elif status == "proven":
            reason = ""
        elif status == "constructor":
            status, reason = "proven", "nothing to prove: the constructed object is compared field by field"
        elif status == "query":
            status, reason = "proven", "nothing to prove: the stored data are read off and compared"
        elif status in ("reals", "checked", "one-sided"):
            # the help says what holds in words of its user, not the kind of the theorem
            status, reason, restricted = "proven", "", EXCEPT_ROUNDING if status == "reals" else reason
        theorems = ";".join(backing(entry)) if status == "proven" else ""
        limits = decisions.get("overrides", {}).get(name, {}).get("limits", "") if status == "proven" else ""
        limits = "; ".join(x for x in (restricted, limits) if x)
        lines.append(call("PROOF_OP", quoted(name), status, quoted(reason), quoted(theorems), quoted(limits)))
    # the rows, the variants, the files and the algorithms, each under a comment on their fields
    limited = decisions.get("row_limits", {})
    lines += ["", "// the rows: key, why it is not certified whatever its operations say, its operations, what a",
              "// certified one is restricted to"]
    lines += [call("PROOF_ROW", quoted(k), quoted(excluded.get(k, "")), quoted(" ".join(sorted(rows.get(k, ())))),
                   quoted(limited.get(k, ""))) for k in used_rows]
    lines += ["", "// the arms that a decision names: operation, value, status, reason"]
    lines += [call("PROOF_VARIANT", quoted(op), quoted(v["literal"]), v["status"], quoted(v["reason"]))
              for op, arms in sorted(decisions.get("variants", {}).items()) for v in arms if op in used_ops]
    lines += ["", "// the values that the certificate tests run where not the default: operation of help, values"]
    lines += [call("PROOF_RUNS", quoted(name), quoted(" ".join(entry["values"])))
              for name, entry in sorted(decisions.get("runs", {}).items())]
    lines += ["", "// the files of src/ and include/: the rows of their tags"]
    lines += [call("PROOF_FILE", quoted(f), quoted(" ".join(sorted(keys)))) for f, keys in sorted(sources.items())]
    lines += ["", "// the built-in algorithms: function, name, the rows of its header and source"]
    lines += [call("PROOF_ALGORITHM", quoted(f), quoted(n), quoted(" ".join(keys)))
              for (f, n), keys in sorted(algorithms.items())]
    # 3. the macros of this inclusion end with it, then the end marker of the layout
    lines += ["", *[f"#undef {m}" for m in MACROS]]
    lines += ["", "// " + "-" * 39 + "  END OF CODE  " + "-" * 40 + " //"]
    return "\n".join(lines) + "\n"


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

# register_algorithm<alg::Standard>(&LinearSys::reach, "standard")
REGISTERED = re.compile(r"register_algorithm<\s*alg::(\w+)\s*>\s*\(\s*&\s*(\w+)::(\w+)\s*,\s*\"(\w+)\"")

HEADER = """\
// proof_table - what docs/coverage/certificates.json says, as a table the library compiles in
//
// Generated by scripts/coverage/coverage.py (proof_table.py); never edited by hand. An includer
// defines one or more of PROOF_COMMIT, PROOF_OP, PROOF_ROW, PROOF_VARIANT, PROOF_RUNS, PROOF_FILE
// and PROOF_ALGORITHM; the file undefines them all at its end, so that it can be included once per
// macro. The strings of a list are separated by blanks, the theorems by ';'.

// Authors:       Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no proofs.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //
"""


def backing(entry):
    """The theorems to name for an operation: the public ones, of those the ones in the namespace of its
    definitions and the instance fields if there are any (certificates.json lists every theorem that mentions a
    definition, private lemmas and results about other objects too)."""
    public = [t["name"] for t in entry.get("theorems", []) if "(private," not in t["name"]]
    spaces = tuple(f"CORALean.{d.removeprefix('CORALean.').rsplit('.', 1)[0]}." for d in entry.get("lean", []))
    own = [t for t in public if t.startswith("instance field") or (spaces and t.startswith(spaces))]
    return own or public or [t["name"] for t in entry.get("theorems", [])]


def algorithms_of(root, sources):
    """`{(function, name): [row]}` of the built-in registrations under src/dynamics."""
    headers = sorted((root / "include" / "cora" / "dynamics").rglob("*.h"))
    out = {}
    for file in sorted((root / "src" / "dynamics").rglob("*.cpp")):
        for struct, cls, operation, name in REGISTERED.findall(file.read_text(encoding="utf-8")):
            declares = re.compile(rf"^(?:template\s*<[^>]*>\s*)?struct {struct}\b[^;]*$", re.M)
            found = [h for h in headers if declares.search(h.read_text(encoding="utf-8"))]
            # the struct of the registering system's folder, else the only one
            system = file.relative_to(root / "src").parts[1]
            found = [h for h in found if system in h.parts] or found
            keys = set()
            for header in found[:1]:
                relative = header.relative_to(root).as_posix()
                implements = "src/" + header.relative_to(root / "include" / "cora").with_suffix(".cpp").as_posix()
                keys.update(sources.get(relative, []), sources.get(implements, []))
            out[(f"{cls}.{operation}", name)] = sorted(keys)
    return out


def quoted(text):
    """A C++ string literal."""
    return json.dumps(text, ensure_ascii=False)


def call(macro, *arguments):
    """A macro call of at most 100 columns a line: arguments on lines of their own, long strings in pieces."""
    one = f"{macro}({', '.join(arguments)})"
    if len(one) <= 100:
        return one
    lines = [f"{macro}("]
    for k, argument in enumerate(arguments):
        comma = "," if k + 1 < len(arguments) else ")"
        pieces = split(argument)
        lines += [f"    {p}" for p in pieces[:-1]] + [f"    {pieces[-1]}{comma}"]
    return "\n".join(lines)


def split(literal, width=92):
    """A literal as adjacent literals of at most `width` columns, cut after a blank, '/', '_' or ';'."""
    if len(literal) <= width or not literal.startswith('"'):
        return [literal]
    text, pieces = literal[1:-1], []
    while len(text) > width - 2:
        cut = max(text.rfind(c, 0, width - 2) for c in " /_;.") + 1
        cut = cut if cut > width // 3 else width - 2
        # never inside an escape
        while (len(text[:cut]) - len(text[:cut].rstrip("\\"))) % 2:
            cut -= 1
        pieces.append(f'"{text[:cut]}"')
        text = text[cut:]
    return pieces + [f'"{text}"']

# ----------------------------------------  END OF CODE  ----------------------------------------- #
