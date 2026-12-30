"""benchmarks - which CORA rows and source lines each ARCH-COMP benchmark instance executes, and how many are bit-exact

The coverage build (GCC --coverage) runs every instance of the label `benchmark` on its own, and
gcov says which lines of which library files (src/, include/) it executed. The `// CORA: <path>.m[:method]`
tags of such a file name its rows; their status comes from docs/coverage/status.json, never re-derived. Certificates
of every kind count; the table of lines says beside them how many rest on the kind `rounded` alone.
`oracle` is bit-exact on the inputs of the row's test, not on this benchmark's path.
The README table counts rows per instance (file-level). `line_counts` counts the executed source lines of a
set of instances (the union, keyed by file and line number) by the status of their file: certified lines
are those of a file all of whose rows are `oracle` (the figure of the paper, panel b). The lines of the files
listed as suggestions (coracpp-algorithms.json: other code checks their answers) are counted apart.

Syntax:
          python scripts/coverage/benchmarks.py [--check [--remeasure] | --files | --render-only] [--only NAME]
                                                [--timeout S] [--jobs N]

Reads:
          docs/coverage/status.json, docs/coverage/cora-inventory.json, the tags of the sources, the preset `coverage`

Writes:
          docs/coverage/benchmarks.json (the lines of each file each instance executed), docs/coverage/benchmarks.md
          and the table between the markers `<!-- BEGIN bit-exact -->` and `<!-- END bit-exact -->` of
          examples/benchmarks/README.md

Checks:
          --check renders the committed measurement against status.json and compares with the
          committed files (no build, seconds); --check --remeasure runs every instance again under
          gcov (hours); --files: every measured file exists (pull request CI); --render-only writes it

Exit code:
          0 if all holds (or the files are written), else 1 with what differs.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       09-November-2026
# Last update:   22-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import difflib
import functools
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import certified_lines  # noqa: E402
import coverage as cov  # noqa: E402


def main():
    # --check runs no benchmark: a stale rendering or a measured file that is gone fails it
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare the committed files, write nothing")
    parser.add_argument("--files", action="store_true", help="only check that every measured file exists")
    parser.add_argument("--remeasure", action="store_true", help="with --check: also run every instance again")
    parser.add_argument("--render-only", action="store_true", help="render the committed measurement")
    parser.add_argument("--carry", metavar="BASE", help="move the measured lines, those of vnncomp.json and "
                        "certified-lines.json too, along the changes since the commit BASE, and name the instances "
                        "whose functions changed")
    parser.add_argument("--only", action="append", default=[], help="measure just this instance")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per instance (default 1800)")
    parser.add_argument("--jobs", type=int, default=1, help="instances at the same time, one thread each (default 1)")
    parser.add_argument("--build-dir", default="build/coverage")
    args = parser.parse_args()
    # the instances come from a measurement, or from the committed file (--render-only)
    root = REPO
    data = root / cov.FOLDER / "benchmarks.json"
    if args.carry:
        carry(root, args.carry)
        args.render_only = True
    committed = cov.load_json(data)
    if args.render_only or args.files or (args.check and not args.remeasure):
        measured = committed.get("instances", {})
        # a file that is gone cannot be tagged: say so before the rendering fails on it
        if args.files or args.check:
            lines = missing_files(root, measured)
            print("\n".join(lines))
            if lines or args.files:
                return 1 if lines else 0
    else:
        build_programs(root, "coverage")
        build = root / args.build_dir
        measured = measure(root, build, args.only or instances(build), args.timeout,
                           committed.get("instances", {}), args.jobs)
        if args.only:
            measured = {**committed.get("instances", {}), **measured}
    # in the order of the committed file, not of ctest, so that the files do not depend on it
    measured = dict(sorted(measured.items()))
    inventory = cov.load_json(root / cov.FOLDER / "cora-inventory.json")
    data_status = cov.load_json(root / cov.FOLDER / "status.json")
    status = data_status.get("rows", {})
    lean = cov.load_json(root / cov.FOLDER / "coralean-status.json").get("rows", {})
    apart, _ = cov.ledger_of(root, inventory["groups"], cov.APART)
    summary = summarize(measured, status, inventory["groups"], root, lean, apart)
    table = lines_by_category(root, measured, status, inventory["groups"], lean, apart,
                              cov.strict_status(data_status))
    # the files to write, by path
    expected = {
        data: dump(measured),
        root / cov.FOLDER / "benchmarks.md": render_markdown(summary, lean, table),
        root / "examples" / "benchmarks" / "README.md": splice(splice(fill_main_tables(
            (root / "examples" / "benchmarks" / "README.md").read_text(encoding="utf-8"), summary),
            render_table(summary)), render_overall(summary), OVERALL_BEGIN, OVERALL_END),
    }
    if args.check:
        stale = [p.relative_to(root).as_posix() for p, text in expected.items()
                 if not p.exists() or p.read_text(encoding="utf-8") != text]
        for name in stale:
            print(f"  {name} is stale; run python scripts/coverage/benchmarks.py --render-only")
        return 1 if stale else 0
    for path, text in expected.items():
        path.write_text(text, encoding="utf-8")
    # no failure: a change of the sources moves lines, and the next measurement repairs it
    vnn = cov.load_json(root / cov.FOLDER / "vnncomp.json").get("instances", {})
    print("\n".join(moved_lines(root, {**measured, **vnn})) or "benchmarks: no measured line has moved")
    print("benchmarks: wrote docs/coverage/benchmarks.json, docs/coverage/benchmarks.md and the README table")
    return 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

REPO = HERE.parents[1]

STATUSES = cov.STATUSES + (cov.OUT,)

BEGIN, END = "<!-- BEGIN bit-exact -->", "<!-- END bit-exact -->"

OVERALL_BEGIN, OVERALL_END = "<!-- BEGIN overall -->", "<!-- END overall -->"

# The text that docs/coverage/benchmarks.md starts with
HEADER = """# What the benchmarks run, and how much of it is bit-exact against CORALean

Generated by `scripts/coverage/benchmarks.py` from a coverage build of the benchmark instances and
the tags of the sources; never edited by hand (docs/CONTRIBUTING.md, "Coverage"). A row counts for an
instance if a source file tagged with it executed a line; the counts are file-level and approximate
(inlined code may count toward the caller). `oracle` means the operation is bit-exact
on its test inputs, not on this benchmark's exact path. Statuses are those of `status.json`.
A row that CORALean marks out of scope (`coralean-status.json`), or that CORA.cpp's ledger does or
lists as not comparable with CORALean (`out-of-scope.md`), can never become `oracle` here: it has a
column of its own and is left out of the bit-exact numerator and denominator, as are the plumbing
rows (constructors and accessors, `is_plumbing`; no operation to compare).
A header counts a row only if the .cpp file that implements it executed a line.
The rows are CORA's public functions and its private ones (`private/priv_*.m`, rows of their class); the
algorithms of CORA.cpp without a CORA function are rows of their own (`coracpp-algorithms.md`) and are
counted in the lines, not in these row numbers.
"""


# What keeps the rows of each family from `oracle`: one entry each, written by hand.
WHY = """## What keeps the rows of each family from `oracle`

- Linear verify (CBC, CBF, HEAT01/02, ISS): `linearSys/verify` is CORALean's sound support-function
  run (`linearSys.verifySupportFunc`); RAND's `priv_verifyRA_zonotope` reach is CORALean's algorithm,
  not CORA's step. The classes `zonotope`, `contSet`, `polytope` are constructors and accessors: no op
  to compare.
- HEAT03, HEAT04, RND02, RND04-06: the subspaces are CORALean's float definitions (bit-exact, `test_lean_krylov`); the
  restart windows, their lifting and the assembly of `linearSys/reach` and of the support function bound are not
  (docs/oracle-requests.md).
- Platoon (PLA): `linParamSys` `initReach`/`post` are CORALean's own mapping-matrix algorithm, not CORA's;
  `expmOneParam` is only `bound`.
- Hybrid (SRA, GRBX, DTN, BRKNC01, SPRE22): on the lean backend the whole reach is CORALean's proven
  one (row `coracpp/hybridAutomaton/reach_sound`, bit for bit:
  `test_lean_hybrid_automaton_reach_sound`); on eigen CORA's steps run, and `guardIntersect` follows
  CORALean's dual bound, not CORA's dichotomic search. LOVO25, CVDP23 and BRKNP01 have no theorem.
- Nonlinear (TRAF22, SPRE22): the `lin` step at tensor order 2 is CORALean's `linReachFloat` (the region
  step, bit for bit: `test_lean_nonlinear_sys_lin_reach`). AINNCS instances on polynomial zonotopes
  step CORALean's `linReachPolyLoopFloat` (`priv_lin_reach_poly`, bit for bit:
  `test_lean_nonlinear_sys_lin_reach_poly`), reduced by `reduceCora` in `post`.
"""


# The rows of the README tables whose name differs from the instance of the benchmark program.
ROW_NAMES = {"Unicycle reach, with the report's disturbance w": "Unicycle-reach-disturbance",
             "Double Pendulum less-robust, the script (no splitting)": "Double_Pendulum-less-robust-script",
             "Docking constraint, polytope and splitting": "Docking-constraint-polygon",
             "CartPole reach, the report's set": "CartPole-reach-report",
             "CartPole reach, the script's set": "CartPole-reach"}

# Plumbing rows (no operation to compare): constructors and accessors, counted apart (docs/coverage/README.md).
PLUMBING_METHODS = {"dim", "generators", "numgens", "isemptyobject", "representsa_emptyObject",
                    "reorder"}


def is_plumbing(key):
    """Whether the row `group/class/method` is plumbing: a constructor or an accessor."""
    parts = key.split("/")
    return len(parts) == 3 and (parts[2] == parts[1] or parts[2] in PLUMBING_METHODS)


def parse_gcov(text, root):
    """`{file: [line numbers]}` of `gcov --json-format --stdout` output: the lines executed at least
    once, of the files (relative to `root`) under src/ and include/ with such a line."""
    decoder, position, executed = json.JSONDecoder(), 0, {}
    root = Path(root).resolve()
    while True:
        position = text.find("{", position)
        if position < 0:
            return {name: sorted(lines) for name, lines in sorted(executed.items())}
        document, position = decoder.raw_decode(text, position)
        base = Path(document.get("current_working_directory", "."))
        for entry in document.get("files", []):
            path = Path(entry["file"])
            path = (path if path.is_absolute() else base / path).resolve()
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                continue
            lines = {line["line_number"] for line in entry.get("lines", []) if line.get("count", 0) > 0}
            if relative.startswith(("src/", "include/")) and lines:
                executed.setdefault(relative, set()).update(lines)


def files_of(entry):
    """The files of one measured instance that executed a line."""
    return sorted(entry.get("lines", {}))


def file_rows(root, name, groups):
    """The row keys that the CORA tags of one file name."""
    path = Path(root) / name
    return [key for kind, tag, _ in cov.tags_of(Path(root), path, True) if kind == "CORA"
            for key, error in [cov.resolve(tag, groups)] if key and not error]


def file_ledger(root, name):
    """The rows of CORA.cpp's ledger (`coracpp/<area>/<name>`) that the tags of one file name."""
    return cov.file_ledger(root, name)


def implemented_rows(root, groups):
    """The rows that some .cpp file of src/ is tagged with: a header may name them too."""
    return {key for path in sorted((Path(root) / "src").rglob("*.cpp"))
            for key in file_rows(root, path.relative_to(root).as_posix(), groups)}


def rows_of_files(root, files, groups):
    """`(rows, only)`: the rows the tags of the files name, and the files with no CORA counterpart."""
    # a header counts a row that a .cpp file implements only if that file executed a line
    implemented, executed = implemented_rows(root, groups), set()
    for name in files:
        if name.endswith(".cpp"):
            executed.update(file_rows(root, name, groups))
    rows, only = [], []
    for name in files:
        keys = file_rows(root, name, groups)
        if name.endswith(".h"):
            keys = [key for key in keys if key not in implemented or key in executed]
        if keys:
            rows.extend(keys)
        elif cov.has_only(Path(root) / name):
            only.append(name)
    return sorted(set(rows)), only


def summarize(measured, status, groups, root, lean=None, apart=None):
    """Per instance: the rows with their status, the files without a counterpart, and the counts.
    `apart` are the rows of CORA.cpp's ledger that are not comparable with CORALean; they and the
    rows out of scope in CORALean are counted apart (lean_out), in neither numerator nor denominator."""
    out, lean, apart = {}, lean or {}, apart or {}
    # an instance that was not measured says why
    for name, entry in measured.items():
        if "lines" not in entry:
            out[name] = {"skipped": entry.get("skipped", "not measured")}
            continue
        rows, only = rows_of_files(root, files_of(entry), groups)
        states = {key: status.get(key, "todo") for key in rows}
        counts = {s: sum(v == s for v in states.values()) for s in STATUSES}
        beyond = [key for key, v in states.items() if v != cov.OUT and
                  (key in apart or lean.get(key, {}).get("status") == "out-of-scope")]
        plumbing = [key for key, v in states.items()
                    if is_plumbing(key) and v != cov.OUT and key not in beyond]
        own = sorted({key for file in files_of(entry) for key in file_ledger(root, file)})
        # the bit-exact rows and those that only a property test backs, of those that can be bit-exact
        excluded = set(plumbing) | set(beyond)
        exact = sum(v == "oracle" for key, v in states.items() if key not in excluded)
        weaker = sum(v == "property" for key, v in states.items() if key not in excluded)
        out[name] = {"rows": states, "only": only, "counts": counts, "total": len(rows),
                     "oracle": exact, "lean_out": len(beyond), "ledger": {k: status.get(k, "todo") for k in own},
                     "plumbing": len(plumbing), "property": weaker,
                     "eligible": len(rows) - counts[cov.OUT] - len(beyond) - len(plumbing)}
    return out


def line_counts(measured, status, groups, root, lean=None, apart=None, evidence=None):
    """`{status: lines, "suggestions": n, "left_out": n, "excluded": {kind: n}, "untagged": n}`: the executed lines
    (a line once) by the worst status of the rows that their file's tags name (`// CORA:`, `// CORA.cpp:`)."""
    # by kind: the files of an excluded kind; left_out: files with excluded rows only; untagged: files with none
    lean, apart = lean or {}, apart or {}
    _, excluded, _ = cov.algorithms_of(root)
    suggested = cov.suggestion_files(root)
    union = {}
    for entry in measured.values():
        for name, numbers in entry.get("lines", {}).items():
            union.setdefault(name, set()).update(numbers)
    implemented = implemented_rows(root, groups)
    executed = {key for name in union if name.endswith(".cpp") for key in file_rows(root, name, groups)}
    out = {s: 0 for s in cov.STATUSES}
    out.update({"suggestions": 0, "untagged": 0, "left_out": 0, "excluded": {}, "not_run": 0, "open_miss": 0})
    for name, numbers in union.items():
        # a suggestion is in neither numerator nor denominator, whatever its status
        if name in suggested:
            out["suggestions"] += len(numbers)
            continue
        # a kind that is not counted whatever its tags (bindings, registries)
        kind = cov.excluded_whatever_tags(name, excluded)
        if kind:
            out["excluded"][kind] = out["excluded"].get(kind, 0) + len(numbers)
            continue
        # a header counts a row that a .cpp file implements only if that file executed a line
        keys = file_rows(root, name, groups)
        if name.endswith(".h"):
            keys = [key for key in keys if key not in implemented or key in executed]
        keys += file_ledger(root, name)
        if not keys:
            kind = cov.excluded_kind(name, excluded)
            if kind:
                out["excluded"][kind] = out["excluded"].get(kind, 0) + len(numbers)
            else:
                out["untagged"] += len(numbers)
            continue
        states = [status.get(key, "todo") for key in keys
                  if status.get(key, "todo") != cov.OUT and not is_plumbing(key) and key not in apart
                  and lean.get(key, {}).get("status") != "out-of-scope"]
        if not states:
            out["left_out"] += len(numbers)
            continue
        # the worst status: the first of `cov.STATUSES` (todo, ..., oracle)
        worst = min(states, key=cov.STATUSES.index)
        # a proven line without the `evidence` of certified_lines.py: "not_run" or "open_miss"
        if worst == "oracle" and evidence:
            for line in numbers:
                state = evidence.state(name, line)
                out["oracle" if state == "certified" else state] += 1
        else:
            out[worst] += len(numbers)
    out["excluded"] = dict(sorted(out["excluded"].items()))
    return out


# the ARCH-COMP categories, in the order of the paper, and the row of the VNN-COMP instances
CATEGORIES = ("AFF", "NLN", "AINNCS")

VNN = "VNN-COMP"


def categories(names, root=None):
    """The ARCH category of each instance, from the section of the benchmark README whose main table
    names it; a `-script` variant goes with its instance. An instance of no category fails the run."""
    found, section = {}, None
    readme = (Path(root) if root else REPO) / "examples" / "benchmarks" / "README.md"
    for line in readme.read_text(encoding="utf-8").split("\n"):
        if line.startswith("## "):
            match = re.match(r"## (\w+) results", line)
            section = match.group(1) if match and match.group(1) in CATEGORIES else None
        elif section and line.startswith("| ") and not line.startswith("| instance"):
            key = readme_instance(line.split("|")[1].strip(), names)
            if key:
                found[key] = section
    for name in names:
        if name not in found and name.removesuffix("-script") in found:
            found[name] = found[name.removesuffix("-script")]
    missing = [name for name in names if name not in found]
    if missing:
        sys.exit(f"benchmarks: no ARCH category for {', '.join(missing)} in examples/benchmarks/README.md")
    return found


def lines_by_category(root, measured, status, groups, lean=None, apart=None, rounded=None):
    """`{category: {"instances": n, **line_counts}}` for AFF, NLN, AINNCS (from the measured ARCH instances)
    and VNN-COMP (the instances of docs/coverage/vnncomp.json), the executed lines counted once per category.
    With `rounded`, the statuses under that kind alone, also `"rounded"`: the certified lines resting on it."""
    which = categories(list(measured), root)
    evidence = certified_lines.load(root)
    runs = {c: {k: m for k, m in measured.items() if which[k] == c and "lines" in m} for c in CATEGORIES}
    vnn = cov.load_json(Path(root) / cov.FOLDER / "vnncomp.json").get("instances", {})
    if done := {k: m for k, m in vnn.items() if "lines" in m}:
        runs[VNN] = done
    out = {}
    for category, done in runs.items():
        out[category] = {"instances": len(done), **line_counts(done, status, groups, root, lean, apart, evidence)}
        if rounded is not None:
            out[category]["rounded"] = line_counts(done, rounded, groups, root, lean, apart, evidence)["oracle"]
    return out


def render_lines(table):
    """The section of docs/coverage/benchmarks.md with the executed source lines per category."""
    # the counted lines by status, then the lines of the excluded kinds
    head = ["category", "instances", "counted lines", "certified", "of it `rounded`", "proven, not run",
            "open miss", "property",
            "ported", "untested", "todo", "suggestions", "left out"]
    lines = ["## Executed source lines, by status", "",
             "The lines of `src/` and `include/` that the instances of a category execute (a line once), by the "
             "worst status of the rows that their file's tags name (`// CORA:`, private functions of CORA "
             "included; `// CORA.cpp:`, the ledger of CORA.cpp's own algorithms and solvers). This is panel (b) "
             "of the status figure of the paper. `certified`: a theorem covers the row, in any kind of certificate "
             "([README](README.md)), a bit-exact certificate test "
             "on lean runs the line, and its function has no open known miss (`certified_lines.py`); `proven, not "
             "run` and `open miss`: proven rows without the second or the third. `of it `rounded``: the certified "
             "lines whose rows need no extended kind. "
             "`suggestions`: files whose answers "
             "other code checks, property tested and not counted ([coracpp-algorithms.md](coracpp-algorithms.md)). "
             "`left out`: files with only rows that "
             "are out of scope, plumbing or not comparable with CORALean. The kinds that are not counted are listed "
             "below.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    # one line per category, then the table of the excluded kinds
    kinds = sorted({k for c in table.values() for k in c["excluded"]})
    for name, c in table.items():
        # in the order of `head`
        numbers = [c[s] for s in ("oracle", "not_run", "open_miss", "property", "ported", "untested", "todo")]
        cells = [numbers[0], c.get("rounded", numbers[0]), *numbers[1:]]
        lines.append(f"| {name} | {c['instances']} | {sum(numbers)} | " + " | ".join(map(str, cells)) +
                     f" | {c['suggestions']} | {c['left_out']} |")
    lines += ["", "### Lines that are not counted, by kind", "",
              "| category | " + " | ".join(kinds) + " | untagged |", "|" + "---|" * (len(kinds) + 2)]
    for name, c in table.items():
        lines.append(f"| {name} | " + " | ".join(str(c["excluded"].get(k, 0)) for k in kinds) +
                     f" | {c['untagged']} |")
    # the reason of each kind
    _, excluded, _ = cov.algorithms_of(REPO)
    lines += ["", "The kinds, with their reasons (`coracpp-algorithms.json`, \"excluded\"):", ""]
    lines += [f"- **{e['kind']}**: {e['reason']}" for e in excluded]
    return "\n".join(lines)


def render_markdown(summary, lean, table=None):
    """docs/coverage/benchmarks.md."""
    lines = [HEADER, render_overall(summary), "", *([render_lines(table), ""] if table else []),
             "## Per instance", "",
             "| instance | rows | oracle | property | ported | untested | todo | out of scope | "
             "CORALean out of scope | plumbing | bit-exact |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        if "skipped" in s:
            lines.append(f"| {name} | not measured: {s['skipped']} | | | | | | | | | |")
            continue
        c = s["counts"]
        lines.append(f"| {name} | {s['total']} | {c['oracle']} | {c['property']} | {c['ported']} | "
                     f"{c['untested']} | {c['todo']} | {c[cov.OUT]} | {s['lean_out']} | "
                     f"{s['plumbing']} | {s['oracle']}/{s['eligible']} |")
    # the rows that are not bit-exact, with the instances that run them
    blocked = {}
    for name, s in summary.items():
        for key, state in s.get("rows", {}).items():
            if state != "oracle" and not is_plumbing(key):
                blocked.setdefault(key, []).append(name)
    # the aggregate: the rows that block the most instances come first
    lines += ["", "## Rows that are not bit-exact, by the number of instances they touch", "",
              "The to-do list for CORALean batches: `CORALean` is what CORALean has for the row "
              "(coralean-status.json).", "",
              "| row | status | CORALean | instances | which |", "|---|---|---|---|---|"]
    for key, names in sorted(blocked.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        state = next(s["rows"][key] for s in summary.values() if key in s.get("rows", {}))
        lines.append(f"| `{key}` | {state} | {lean.get(key, {}).get('status', '-')} | {len(names)} | "
                     f"{', '.join(names)} |")
    # the files without a CORA counterpart, with the number of instances that run them
    lines += ["", "## Files with no CORA counterpart", ""]
    apart = {}
    for name, s in summary.items():
        for file in s.get("only", []):
            apart.setdefault(file, []).append(name)
    lines += [f"- `{file}`: {len(names)} instance{'s' * (len(names) != 1)}"
              for file, names in sorted(apart.items())]
    lines += ["", WHY.rstrip("\n")]
    # the algorithms of CORA.cpp's ledger that the instances run: no CORA function of their own
    lines += ["", "## CORA.cpp's own algorithms and solvers that the instances run", "",
              "No CORA function of their own (`coracpp-algorithms.json`, [coracpp-algorithms.md]"
              "(coracpp-algorithms.md)); their status is computed like that of a CORA row.", ""]
    own = {}
    for name, s in summary.items():
        for key, state in s.get("ledger", {}).items():
            own.setdefault(key, [state, []])[1].append(name)
    lines += [f"- `{key}` ({state}): {len(names)} instance{'s' * (len(names) != 1)}"
              for key, (state, names) in sorted(own.items())]
    lines += ["", "## Per instance, the rows that are not bit-exact", ""]
    for name, s in summary.items():
        if "rows" not in s:
            continue
        rest = [f"`{k}` ({v})" for k, v in sorted(s["rows"].items()) if v != "oracle"]
        lines += [f"<details><summary>{name}: {s['oracle']}/{s['eligible']}</summary>", "",
                  ", ".join(rest) if rest else "none", "", "</details>", ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def render_table(summary):
    """The table of the README: bit-exact rows per instance."""
    lines = ["| instance | bit-exact vs CORALean | not bit-exact | out of scope (CORALean, CORA.cpp or plumbing) |",
             "|---|---|---|---|"]
    for name, s in summary.items():
        if "skipped" in s:
            lines.append(f"| {name} | - | not measured | - |")
        else:
            lines.append(f"| {name} | {s['oracle']}/{s['eligible']} | {s['eligible'] - s['oracle']} | "
                         f"{s['total'] - s['eligible']} |")
    return "\n".join(lines)


def splice(readme, table, begin=BEGIN, end=END):
    """The README with the text between its markers (the markers are added at the end if missing)."""
    block = f"{begin}\n{table}\n{end}"
    if begin in readme and end in readme:
        head, _, rest = readme.partition(begin)
        _, _, tail = rest.partition(end)
        return head + block + tail
    return readme.rstrip("\n") + "\n\n" + block + "\n"


def render_overall(summary):
    """The sentence of the README summary that quotes the bit-exact share over all instances."""
    done = [s for s in summary.values() if "skipped" not in s]
    x, y = sum(s["oracle"] for s in done), sum(s["eligible"] for s in done)
    return (f"Over the {len(done)} instances, {x} of {y} rows ({100 * x / y:.1f}%) that they execute and "
            "that can be bit-exact are bit-exact against CORALean's `nearest` oracle (the rows summed "
            "per instance, CORA's private functions included; constructors and accessors are left out, see "
            "`docs/coverage/README.md`).")


def readme_instance(name, keys):
    """The key of `benchmarks.json` that a row of the README tables names, or None."""
    squeeze = lambda text: re.sub(r"[^a-z0-9]", "", text.lower())  # noqa: E731
    name = ROW_NAMES.get(name, name)
    return next((k for k in keys if squeeze(k) == squeeze(name)), None)


def fill_main_tables(readme, summary):
    """The README with the column `oracle check (rows)` of its main tables filled from the summary,
    cell by cell (the other columns stay); a row of the table that no instance matches is left."""
    out, column = [], None
    for line in readme.split("\n"):
        cells = line.split("|")
        if line.startswith("| instance |") and "oracle check (rows)" in line:
            column = [c.strip() for c in cells].index("oracle check (rows)")
        elif not line.startswith("|"):
            column = None
        elif column is not None and not line.startswith("|---") and len(cells) > column:
            key = readme_instance(cells[1].strip(), summary)
            s = summary.get(key, {})
            if "rows" in s:
                cells[column] = f" {s['oracle']}/{s['eligible']} bit-exact, {s['property']} property "
                line = "|".join(cells)
        out.append(line)
    return "\n".join(out)


# Measuring ---------------------------------------------------------------------------------------

# gcov, not a trace at `detail::InputChecks`: the private steps (`priv_*`) carry tags and never pass an entry.

def instances(build):
    """The names of the `benchmark` tests of the build, in ctest's order."""
    listing = subprocess.run(["ctest", "--test-dir", str(build), "-N", "-L", "benchmark"], text=True,
                             capture_output=True, check=True).stdout
    return re.findall(r"Test\s+#\d+: benchmark/(\S+)", listing)


def gcov_lines(folder, root):
    """`{file: [line numbers]}` that the counters under `folder` (GCOV_PREFIX of the run) say executed."""
    notes = sorted(Path(folder).rglob("*.gcda"))
    # gcov looks for the notes of the compiler beside the counters
    for counter in notes:
        note = counter.with_suffix(".gcno")
        note.symlink_to(Path("/") / note.relative_to(folder))
    executed = {}
    for start in range(0, len(notes), 100):
        out = subprocess.run(["gcov", "--json-format", "--stdout", *map(str, notes[start:start + 100])],
                             text=True, capture_output=True, cwd=folder).stdout
        for name, numbers in parse_gcov(out, root).items():
            executed.setdefault(name, set()).update(numbers)
    return {name: sorted(numbers) for name, numbers in sorted(executed.items())}


def dump(instances):
    """The text of a measurement file: one line per file, its line numbers on it."""
    text = json.dumps({"instances": instances}, indent=1, sort_keys=True)
    return re.sub(r"\[\s*(\d[\d,\s]*?)\s*\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text) + "\n"


# Over the time limit under gcov: the same steps on a part (Docking: a quarter of the set's widths).
MEASURE_ENVIRONMENT = {"Docking-constraint-polygon": {"CORACPP_DOCKING_PIECE": "0.25,1,1,0,0"}}


def measure(root, build, names, timeout, committed, jobs=1):
    """`{instance: {"lines": {file: [...]}}}` or `{"skipped": reason}`, `jobs` instances at the same time."""
    with ThreadPoolExecutor(jobs) as pool:
        found = pool.map(lambda name: measure_one(root, build, name, timeout, committed.get(name, {})), names)
        return dict(zip(names, found, strict=True))


def measure_one(root, build, name, timeout, committed):
    """The measurement of one instance, with counters of its own (GCOV_PREFIX). An instance that the machine
    is too small for (ctest: Skipped) keeps its committed measurement. With one thread: more wait for each
    other at every line's counter (RND06: hours instead of 38 minutes)."""
    with tempfile.TemporaryDirectory() as counters:
        # its own process group, so that a timeout stops the program and not only ctest
        process = subprocess.Popen(["ctest", "--test-dir", str(build), "-R", f"^benchmark/{re.escape(name)}$",
                                    "--timeout", str(timeout)], text=True, stdout=subprocess.PIPE,
                                   start_new_session=True,
                                   env={**os.environ, "OMP_NUM_THREADS": "1", "GCOV_PREFIX": counters,
                                        **MEASURE_ENVIRONMENT.get(name, {})})
        try:
            output, _ = process.communicate(timeout=timeout + 30)
            code = process.returncode
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            code, output = -1, ""
        if code == 0 and "Skipped" in output and committed:
            print(f"{name}: skipped here (not enough memory), the committed measurement stands", flush=True)
            return committed
        if code != 0:
            print(f"{name}: failed or over {timeout} s", flush=True)
            return {"skipped": f"failed or over {timeout} s"}
        result = {"lines": gcov_lines(counters, root)}
    print(f"{name}: {len(result['lines'])} files", flush=True)
    # what differs from the committed measurement, to find a machine-dependent instance
    old, new = set(files_of(committed)), set(files_of(result))
    if old and old != new:
        print(f"  {name}: only committed {sorted(old - new)}, only measured {sorted(new - old)}", flush=True)
    return result


def build_programs(root, preset):
    """Configures and builds the benchmark programs of the preset `coverage`."""
    targets = sorted(p.stem for p in (Path(root) / "examples/cpp/benchmarks").glob("benchmark_*.cpp"))
    subprocess.run(["cmake", "--preset", preset], cwd=root, check=True)
    subprocess.run(["cmake", "--build", "--preset", preset, "--target", *targets], cwd=root, check=True)


# ============================================  CHECK  =========================================== #

def carry_lines(old, new, numbers):
    """The numbers of the same lines after a change of a file from `old` to `new` (lists of lines), and whether
    a function with a measured line changed, so that its measurement no longer holds."""
    target, changed = {}, []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            target.update(zip(range(i1 + 1, i2 + 1), range(j1 + 1, j2 + 1), strict=True))
        else:
            changed.append((j1, j2))
    carried = [target[n] for n in numbers if n in target]

    # the lines of the function around the lines i, ..., j - 1: up to a line that starts in the first column
    def around(text, i, j):
        while i > 0 and not re.match(r"[A-Za-z}]", text[i - 1]):
            i -= 1
        while j < len(text) and not text[j].startswith("}"):
            j += 1
        return range(i + 1, j + 1)

    def is_code(lines):
        code = [line for line in lines if line.strip() and not line.lstrip().startswith(("//", "#include"))]
        # a declaration of a member runs nothing
        return any(not re.match(r"[^={}()]*\([^{}=]*\)[^{}=]*;$|[^({=]*;$", line.strip()) for line in code)

    stale = len(carried) < len(numbers)
    for j1, j2 in changed:
        if j2 > j1 and is_code(new[j1:j2]) and new[j1:j2][0][:1].isspace():
            stale = stale or bool(set(around(new, j1, j2)) & set(carried))
    return carried, stale


def carry(root, base):
    """Moves the lines of benchmarks.json, vnncomp.json and certified-lines.json along the changes since `base`,
    whose numbers were right, and prints the instances to measure again. The hashes of certified-lines.json stay,
    so `certified_lines.py check --fresh` still names what changed since the tests ran."""
    def committed(name):
        """The text of a file at `base`, "" if it is not there."""
        return subprocess.run(["git", "show", f"{base}:{name}"], cwd=root, text=True, encoding="utf-8",
                              capture_output=True).stdout

    @functools.cache
    def texts(file):
        """The lines of a file at `base` and now, or None if they are the same or the file is gone."""
        old, now = committed(file).split("\n"), root / file
        new = now.read_text(encoding="utf-8").split("\n") if now.exists() else old
        return None if old == new else (old, new)

    again = {}
    for name in ("benchmarks.json", "vnncomp.json"):
        entries = json.loads(committed(f"{cov.FOLDER}/{name}"))["instances"]
        for instance, entry in entries.items():
            for file, numbers in entry.get("lines", {}).items():
                if texts(file):
                    entry["lines"][file], stale = carry_lines(*texts(file), numbers)
                    # the bindings run when the module loads, and are left out of the shares
                    if stale and not file.startswith("src/global/python/"):
                        again.setdefault(file, []).append(instance)
        (root / cov.FOLDER / name).write_text(dump(entries), encoding="utf-8")
    # the certificate tests: the lines run and the ends of the functions
    data = json.loads(committed(f"{cov.FOLDER}/{certified_lines.DATA}"))
    for file, entry in data["files"].items():
        if texts(file):
            entry["lines"] = carry_lines(*texts(file), entry["lines"])[0]
            ranges = [carry_lines(*texts(file), limits)[0] for limits in entry["functions"]]
            entry["functions"] = [limits for limits in ranges if len(limits) == 2]
    (root / cov.FOLDER / certified_lines.DATA).write_text(certified_lines.dump(data), encoding="utf-8")
    for file, names in sorted(again.items()):
        print(f"  {file}: a measured function changed; measure again: {', '.join(names)}")


def missing_files(root, measured):
    """The lines that say which instances list a file that is gone, and how to measure them again."""
    gone = {name: [f for f in files_of(entry) if not (Path(root) / f).exists()]
            for name, entry in measured.items()}
    gone = {name: files for name, files in gone.items() if files}
    lines = [f"  {name}: {file} no longer exists" for name, files in gone.items() for file in files]
    if gone:
        only = " ".join(f"--only {name}" for name in gone)
        lines.append("docs/coverage/benchmarks.json lists files that a change deleted or renamed. Measure these "
                     f"instances again (coverage preset, minutes each):\n"
                     f"  python3 scripts/coverage/benchmarks.py {only}")
    return lines


def moved_lines(root, measured):
    """The lines that say which measured numbers are a comment, blank or past the end today: the file changed
    since, so all its numbers are off, and proven lines would count as not run."""
    sources, moved = {}, {}
    for name, entry in measured.items():
        for file, numbers in entry.get("lines", {}).items():
            path = Path(root) / file
            if file not in sources:
                sources[file] = path.read_text(encoding="utf-8").split("\n") if path.exists() else None
            text = sources[file]
            if text is not None and any(n > len(text) or not text[n - 1].strip()
                                        or text[n - 1].lstrip().startswith("//") for n in numbers):
                moved.setdefault(file, []).append(name)
    lines = [f"  {file}: its lines moved after they were measured for {', '.join(names)}"
             for file, names in sorted(moved.items())]
    if moved:
        only = " ".join(f"--only {name}" for name in sorted({n for names in moved.values() for n in names}))
        lines.append(f"Measure them again (vnncomp.json with vnncomp.py):\n"
                     f"  python3 scripts/coverage/benchmarks.py {only}")
    return lines


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
