"""coverage - how much of CORA CORA.cpp has, and how much of it is checked: computed from the tree

Tags: `// CORA: <path>.m[:method]` in a source or a C++ test (`# CORA:` in Python), `// CORA.cpp only:
<reason>` in a source with no CORA file, `// CORA.cpp: coracpp/<area>/<name>` in a source (or a test) of an
algorithm of the ledger docs/coverage/coracpp-algorithms.json, `// PROPERTY: <path>.m` a test of a stated
property on random inputs with fixed seeds, `// ORACLE: <path>.m` a test against CORALean; `<path>` is the CORA
file (a ledger key `coracpp/...` replaces it for the algorithms of CORA.cpp). An ORACLE test certifies its rows
only if docs/coverage/certificates.json lists it as certified: every oracle operation it calls evaluates a
CORALean definition with a soundness theorem (#641); otherwise the row falls back to `property` or `ported`.

Syntax:
          python scripts/coverage/coverage.py [--check] [--accept-drop <row>]... [--accept-debt] [--summary]

Reads:
          docs/coverage/cora-inventory.json (the rows), coralean-status.json (what CORALean has),
          out-of-scope.md (the ledger), coracpp-algorithms.json (CORA.cpp's own algorithms and the kinds
          that are not counted), certificates.json (the oracle operations and the theorems behind them),
          and the tags of the sources and the tests

Writes:
          docs/coverage/status.json, README.md, coracpp-algorithms.md, certificates.md and
          <group>/<class>.md and src/global/proof_table.def (proof_table.py); never by hand;
          --summary prints the totals per group and class (no committed file holds totals)

Checks:
          --check: the files are current; every tag names an inventory row; every public operation
          has a tag or a reason; no row falls below its committed status; no row becomes oracle debt;
          every suggestion (`suggestions` of coracpp-algorithms.json) is property tested and names what
          checks it; every source file that an ARCH-COMP or VNN-COMP instance executes is tagged to a row or is
          in a kind that is not counted (coracpp-algorithms.json, "excluded"), whose files carry no tag unless
          the kind says `whatever_tags`

Exit code:
          0 if all holds (or the files are written), else 1 with what is wrong.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.5, Claude Sonnet 5.6
# Written:       02-November-2026
# Last update:   22-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import fnmatch
import importlib.util
import json
import re
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent

# the folder of the tables and the data of the checks, relative to the repository (above the imports: see inventory.py)
FOLDER = "docs/coverage"

sys.path.insert(0, str(HERE))

import cora_rows  # noqa: E402
import inventory as inventory_file  # noqa: E402
import proof_table  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="verify, write nothing")
    parser.add_argument("--accept-drop", action="append", default=[], metavar="ROW",
                        help="accept that ROW (group/class/method) fell below its committed status")
    parser.add_argument("--accept-debt", action="store_true", help="accept rows that become oracle debt")
    parser.add_argument("--summary", action="store_true", help="print the totals as markdown, check nothing")
    args = parser.parse_args()
    # the totals, without the rows that are not comparable with CORALean
    if args.summary:
        inventory = load_json(REPO / FOLDER / "cora-inventory.json")
        lean = load_json(REPO / FOLDER / "coralean-status.json").get("rows", {})
        status = cora_status(load_json(REPO / FOLDER / "status.json").get("rows", {}))
        apart, _ = ledger_of(REPO, inventory["groups"], APART)
        print(summary(inventory["groups"], status, lean, set(apart)), end="")
        every, strict, due, waiting = certified_share(load_json(REPO / FOLDER / "status.json"))
        print(f"\nCertified public functions, counted kinds: {every} of {due} ({100 * every / due:.1f} %).\n"
              f"Certified public functions, `rounded` alone: {strict} of {due} ({100 * strict / due:.1f} %).")
        if waiting:
            print(f"Would be certified with theorems at the reals: {waiting} more "
                  f"({100 * (every + waiting) / due:.1f} %).")
        by_kind = kind_counts(load_json(REPO / FOLDER / "status.json"))
        print("By kind: " + ", ".join(f"`{k}` {n}" for k, n in by_kind.items()) + ".")
        return 0
    # the checks, or the generated files
    cora = inventory_file.cora_checkout()
    problems, warnings = run(REPO, args.check, args.accept_drop, args.accept_debt, cora)
    for warning in warnings:
        print(f"WARNING: {warning}")
    for problem in problems:
        print(f"  {problem}")
    # the verdict
    if problems:
        print(f"coverage: {len(problems)} problems")
        return 1
    print("coverage: all constraints hold" if args.check else f"coverage: wrote {FOLDER}/")
    return 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

REPO = HERE.parents[1]

STATUSES = ("todo", "untested", "ported", "property", "oracle")

OUT = "out-of-scope"

RANK = {name: i for i, name in enumerate(STATUSES + (OUT,))}

LEAN_HAS = ("proved", "float", "bound")

GROUP_ORDER = cora_rows.GROUPS

ORACLE_HELPER = re.compile(r"oracle_testing")

INEXACT_TEST = re.compile(r"_(agreement|enclosure|bound)$")

ORACLE_SKIP = re.compile(r"\bavailable\(\)|\bneeds_oracle\b")

# an ORACLE tag may say the kind of its certificate: `// ORACLE: <path>.m [reals]`
TAG = re.compile(r"^(?://|#) (CORA\.cpp|CORA|PROPERTY|ORACLE): (\S+)(?:\s+\[([a-z-]+)\])?\s*$")

ONLY = re.compile(r"^// CORA\.cpp only: \S")

SEED = re.compile(r"Rng\s+\w+\(\s*\d+\s*\)|Rng\(\s*\d+\s*\)|manual_seed\(|default_rng\(\s*\d+|"
                  r"RandomState\(\s*\d+|random\.seed\(|Random\(\s*\d+")

# the oracle operations, the CORALean theorems behind them and the tests they certify (#641)
CERTIFICATES = "certificates.json"

# the kinds of certificates (certificates.py): all count, the extended ones are marked
ROUNDED = "rounded"
EXTENDED_TITLES = {"constructor": "the object is CORALean's own construction, field by field",
                   "query": "stored data read off or rearranged: nothing to prove",
                   "reals": "the theorem is about the definition at the reals, the rounding is not covered",
                   "checked": "the oracle checks the answer up to a tolerance; a theorem says what that means",
                   "one-sided": "a theorem proves one of the two answers of the verdict"}
EXTENDED = tuple(EXTENDED_TITLES)

# whether the kind `reals` makes a row `oracle` (decided 28-12-2026: all kinds count), else an extra number
REALS_COUNT = True

# CORA.cpp's own algorithms (rows `coracpp/<area>/<name>`) and the kinds not counted: coracpp-algorithms.json
LEDGER_FILE = "coracpp-algorithms.json"

LEDGER_PREFIX = "coracpp/"

LEAN_NOT_ORACLE = "CORALean has it (proved, float or bound) and CORA.cpp does not yet check against it"

# the introduction of docs/coverage/README.md
HEADER = """# CORA coverage

How much of CORA CORA.cpp has, and how much of it is checked against CORALean. Generated by
`scripts/coverage/coverage.py` from the tags of the tree; `ctest` fails if these files are stale.

Rows are the method files of CORA's classes ({{commit}}, `cora-inventory.json`), the files of their
`private/` folders included (`contDynamics/linearSys/priv_verifyRA_zonotope`). A row is:

| Status | Means |
|---|---|
| `todo` | no source file tags it (`// CORA: <path>.m` in `src/` or `include/`) |
| `untested` | a source tags it, but a C++ test and a Python test do not both declare it (a private function of CORA and a row of CORA.cpp's ledger have no Python API: a C++ test is enough) |
| `ported` | a C++ test (`// CORA: <path>.m`) and a Python test (`# CORA: <path>.m`) declare it (a C++ test alone for the private and ledger rows) |
| `property` | ported, and a test declares a property on randomized inputs with fixed seeds (`// PROPERTY: <path>.m`), or compares it with CORALean by tolerance or containment (`// CORA: <path>.m` in a test `tests/**/oracle/*_{agreement,enclosure,bound}`) |
| `oracle` | ported, and a test compares it with CORALean (`// ORACLE: <path>.m`, in `tests/**/oracle/` or `test_lean*`): the lean backend bit-exact at `nearest`, and every oracle operation the test calls is proven in CORALean ([certificates.md](certificates.md)) |
| `out-of-scope` | listed in [out-of-scope.md](out-of-scope.md) with a reason |

To raise a row, add the tag with the test that earns it; `python scripts/coverage/coverage.py`
rewrites these files. A single-file class names its method: `// CORA: specification/stl.m:until`
(`:method` is not needed for the file's own name).

`ctest` runs `coverage.py --check` first: a row may not fall below the status in `status.json`
(`--accept-drop <row>` records a drop), and no row may become **oracle debt**, `ported` or
`property` while CORALean has it (`--accept-debt`). `coverage.py --summary` prints the totals.
"""  # noqa: E501 (the table rows of the generated README are one line each)

# the certificates: certified means proven
HEADER += """
**Kinds of certificates.** A certificate of the kind `rounded` says that the function is right except for rounding
errors: the oracle evaluates a definition whose theorem holds for that very run, and CORA.cpp agrees with it bit for
bit. For some functions of the overview (panel (a) of the status figure) a certificate says less; `certificates.json`
carries the kind of each, [certificates.md](certificates.md) lists them in tables of their own with the reason, and
`coverage.py --summary` prints the certified share with the counted kinds, with `rounded` alone, and what `reals`
would add:

- `constructor`: the object that CORA.cpp builds is compared field by field, bit for bit, with CORALean's own
  construction of the same input by its structure or smart constructor (also where the constructor checks,
  normalises or fills defaults). The inputs are raw fields, and the reply is the constructed object after at least one
  proven operation or evaluation of it (a support value, a point, the flow at a point), so that a swapped or lost field
  shows. An operation that only parses and prints the same text is not enough.
- `query`: the function reads off or rearranges stored fields (a dimension, a size, a count, a field); its answer
  is compared bit for bit with CORALean's, which reads it off the object it builds of the same raw data. There is
  nothing to prove. A query with a theorem (which entry goes where, `isnan`, the matrix polytope without vertices)
  is `rounded`; a function that computes its answer is no query.
- `reals`: the definition that the oracle evaluates at `nearest` is generic in the scalar, a theorem at the reals says
  that it is right (exact, outer, inner or a sound verdict), and CORA.cpp agrees bit for bit with the float run. The
  rounding is not covered. A definition that exists only at the reals, or a theorem about another definition than
  the one that runs, never counts. (The switch `REALS_COUNT` of `coverage.py` can leave this kind out of `oracle`.)
"""  # noqa: E501

# the answers that are checked
HEADER += """- `checked`: CORALean does not have the algorithm (eigenvalues, a clipping library, a solver), so the oracle takes
  CORA.cpp's answer, with a witness such as a factorization, and checks it in exact arithmetic up to a tolerance
  (`row_limits` names it). A theorem says what an accepted answer means for the exact sets, and the test shows that
  wrong answers are refused. This holds for the inputs that the test runs; the algorithm itself is not proven.
"""  # noqa: E501

# the verdicts proven in one answer, and what never counts
HEADER += """- `one-sided`: the function answers yes or no, a theorem proves one of the two answers, both are compared bit for bit,
  and `row_limits` of the decisions says which answer is proven: the one a user relies on (contained, disjoint,
  empty, ...).

A function whose matrices come from a matrix exponential or logarithm computes, while programs are checked (on lean),
a proven bound of their distance to the exact ones (CORALean's `sampledDistanceFloat`, at directed rounding) and
refuses them unless it is of rounding size; the test checks that the bound is that of the oracle bit for bit.

Not certificates: a comparison with a tolerance or by containment without such a theorem, a value up to the accuracy of a solver, a definition
without any theorem, and another formula than CORA.cpp's. A row at `oracle` by extended certificates only is listed
under `extended` in `status.json` with the status it has without them.

All kinds count, in panel (a) and in panel (b); the figure shows `reals`, `checked` and `one-sided` as partial
certificates. [benchmarks.md](benchmarks.md) prints next
to the certified lines how many of them rest on `rounded` alone. A row that several tests certify is `rounded` if one of them is; else it takes the
weakest kind of the operations it needs (`constructor` before `query` before `reals` before
`checked` before `one-sided`), or the weaker
one that `row_kinds` of the decisions names (half of what a user relies on is proven), and says so: in
`certificates.json`, in the column `Certificate` of the class tables, in `status.json` (`extended`) and on the tag line
of its test (`// ORACLE: <path>.m [reals]`), without which `coverage.py --check` fails.

"""  # noqa: E501

# what an ORACLE test needs
HEADER += """**Certified means proven (#641).** A bit-exact test says that CORA.cpp computes what a CORALean definition computes;
that is a certificate only if CORALean proves the definition sound. [certificates.json](certificates.json) lists
every oracle operation that an ORACLE test calls: the definition it evaluates, the theorem that makes it sound (an
enclosure, an exact result, an inner approximation or a sound verdict), or what is missing. An ORACLE test certifies
a row only if the operations that the row's method names (all the test's operations if none does) are proven, or
compute nothing to prove; otherwise the row is `property` if a property test backs it, else `ported`. The nearest
run must execute the proven algorithm, and the script never guesses: an operation whose definition it cannot match
to a named theorem, or that branches on the dtype or the rounding mode, is unproven until a reviewed decision says
why it is not; rows whose parameters a handler computes without a theorem are excluded in `rows` of the decisions.
[certificates.md](certificates.md) is the table. `python scripts/coverage/certificates.py <CORALean>` regenerates
the inventory (`--check` compares it, and fails on an undecided operation or a decision that no longer holds); the
reviewed decisions, each with its reason, are in [certificates-decisions.json](certificates-decisions.json).
"""  # noqa: E501

# the ledger of CORA.cpp's own algorithms
HEADER += """
**What the certified share means.** The benchmark report and panel (b) of the status figure count the lines that a
benchmark executes. A line is certified if it belongs to a proven algorithm: its rows are at `oracle`, so the
computation has a theorem and is compared bit for bit with CORALean on the lean backend. The benchmarks may run on
another backend: the share then says that the algorithm is proven, not that the run is certified, since a certificate
holds only for the lean backend. Where another backend takes another path than lean, only the lines that really run
count: `alg::Standard` takes its proven steps on lean and those of CORA on eigen, so a benchmark on eigen gets nothing
for the proven ones. Such paths therefore have files and rows of their own.
A function with an open known miss, a deliberate error that no certificate test notices, does not count; a unit test is
enough only for an error in a refusal of inputs (`certified_lines.py`).

**CORA.cpp's own algorithms.** The algorithms and solvers that the ARCH-COMP and VNN-COMP instances run and
that have no CORA function (energy, exp-ball, Lyapunov, Krylov windows, linprog, ...) are rows `coracpp/<area>/<name>`
of [coracpp-algorithms.json](coracpp-algorithms.json); [coracpp-algorithms.md](coracpp-algorithms.md) lists
them with their status and files. A source names its row with `// CORA.cpp: <key>`, a test with the same
line, `// PROPERTY:` or `// ORACLE:`; the status is computed as for a CORA row. The same file lists the kinds of
files that are not algorithmic and not counted in panel (b) of the status figure (Python bindings, tensor
operations and backends, threads, options, errors, display, settings, class plumbing); the bindings and the
registries of names are left out whatever tags their files carry. `coverage.py --check` fails
for an executed file that is tagged to no row and is in none of these kinds.
"""

# the suggestions, which need no proof
HEADER += """
**Suggestions.** Code that only makes suggestions which other code then checks needs no proof: a wrong suggestion
costs time or an answer, never a guarantee. The list `suggestions` of [coracpp-algorithms.json](coracpp-algorithms.json)
names its `rows` and `files` with a `reason` and what checks it: `checked_by`, a row at `oracle` with a theorem, or
`"affects": "falsified"` with the `evaluation` (`file`, `function`) that every counterexample passes, where no theorem
is needed. The lines of these files leave the count of panel (b), certified and not, and have a number of their own
([benchmarks.md](benchmarks.md)); the status of the rows does not change. `coverage.py --check` fails if such a row is
below `property`, if what checks it is missing or not certified, or if a listed file carries a row that is no
suggestion. A file belongs on the list only if every caller checks its answer; when in doubt it stays in the count.
"""

# every row that the instances execute is tested
HEADER += """
**Every executed row is property tested.** A row that a source file names which an ARCH-COMP or a VNN-COMP
instance executes is `property`, `oracle` or out of scope, constructors and accessors too; `coverage.py --check`
fails otherwise. Line by line, `python scripts/coverage/property_lines.py` lists the executed lines that neither a
certificate test nor a property test runs (a build of the preset `coverage`; its docstring).
"""

# how the lines are counted
HEADER += """
**How the lines are measured.** The ARCH-COMP instances (`benchmarks.py`), the certificate tests
(`certified_lines.py`) and the VNN-COMP instances (`vnncomp.py`, a build with torch) run at `-O0`: optimized code
has no counter for some of its lines. Three instances do not finish in ten hours there: `CartPole-reach-report`,
`HEAT04` and `RND06` keep the lines of an `-O3` build, without the line numbers that have no counter at `-O0`.
"""

# the plumbing rows of the benchmark report
HEADER += """
**Plumbing rows.** The benchmark report (`benchmarks.py`) counts the bit-exact rows of an instance
against the rows that can be: a row with no operation to compare is left out of the denominator and
of the numerator, as the rows that CORALean marks out of scope are. The rule is `is_plumbing` in the
script: the constructor of a class (the method is named as the class), and `dim`, `generators`,
`numgens`, `isemptyobject`, `representsa_emptyObject`, `reorder`. They have a column of their own
in `benchmarks.md`; the status of the row in `status.json` does not change. A row that CORA.cpp
implements but CORALean will not formalize is listed under "Not comparable with CORALean" in
[out-of-scope.md](out-of-scope.md), with its reason, and is left out the same way; it is no oracle
debt either (`coverage.py --summary`).

**Constructors and class rows.** A constructor (or a class row such as `contSet/contSet`) is
`oracle` only when a test compares the fields of the object it constructs with the oracle's own
construction of the same object (`// ORACLE: <path>.m`), as the polynomial zonotope's constructor
is compared with the op `polyZonotope.constructor`. A constructor that computes (normalizes, drops
zero generators, merges) counts when that computed output is compared. A plain storage constructor,
which keeps its arguments, has nothing to compare: it stays `ported` and is plumbing in the
benchmark report. An oracle op that parses the object and prints it again (`ellipsoid.construct`)
does not construct anything and earns no tag.
"""

# the constructors, which are no oracle debt
HEADER += """
A constructor row (the method is named as the class) is never oracle debt: no operation of CORALean
constructs a set, so a `ported` or `property` constructor has nothing to compare, and is counted as not
comparable with CORALean (`is_constructor` in `coverage.py`; a rule, not a list). It becomes `oracle`
when a test compares the construction, as above.
"""


# ------------------------------------------------------------------------------------ the tree

def load_json(path):
    """A JSON file, {} if there is none."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def conventions():
    """The conventions test of the repository, whose notion of an operation file is reused."""
    path = REPO / "tests" / "global" / "test_coding_conventions.py"
    spec = importlib.util.spec_from_file_location("test_coding_conventions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows_of(groups):
    """The rows `(group, class, method)` of an inventory, in its order."""
    return [(g, c, m) for g in GROUP_ORDER for c, ms in groups.get(g, {}).items() for m in ms]


def read(path):
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")


def tree_files(root, patterns):
    return sorted({p for pattern in patterns for p in root.glob(pattern) if p.is_file()})


def source_files(root):
    return tree_files(root, ["src/**/*.cpp", "src/**/*.h", "include/**/*.h"])


def test_files(root):
    own = {"test_coverage.py", "test_coding_conventions.py"}
    return [p for p in tree_files(root, ["tests/**/test_*.cpp", "tests/**/test_*.py"])
            if p.name not in own]


def tags_of(root, file, source):
    """The tags of a file: `(kind, path, line)`. A source names its CORA files in its leading
    comment block; a test anywhere, one tag to a line, from the first column."""
    out, lines = [], read(file)
    for number, line in enumerate(lines, 1):
        # a source's header ends at BEGIN CODE (empty lines separate its blocks)
        if source and (line.startswith("// ----") or (line.strip() and not line.startswith("//"))):
            break
        found = TAG.match(line)
        if found:
            out.append((found.group(1), found.group(2), number))
    return out


def has_only(file):
    """Whether the leading comment block of a source says `CORA.cpp only: <reason>`."""
    block = []
    for line in read(file):
        if line.startswith("// ----") or (line.strip() and not line.startswith("//")):
            break
        block.append(line)
    return any(ONLY.match(line) for line in block)


def resolve(path, groups, ledger=None):
    """`(row key or None, error or None)` of a tag's path: None, None for a file without a row. A key
    `coracpp/<area>/<name>` is a row of the ledger of CORA.cpp's own algorithms (`ledger`, if given)."""
    if path.startswith(LEDGER_PREFIX):
        known = ledger is None or path in ledger
        return (path, None) if known else (None, f"`{path}` is no row of {FOLDER}/{LEDGER_FILE}")
    base, _, method = path.partition(":")
    try:
        row = cora_rows.row_of_path(base)
    except ValueError as error:
        return None, f"{error}" if base.endswith(".m") else f"`{path}` is no CORA file: it ends in .m"
    if row is None:
        return None, None
    group, cls, name = row
    name = method or name or cls
    if method and row[2]:
        return None, f"`{path}`: only a single-file class has `:method`"
    if name not in groups.get(group, {}).get(cls, []):
        return None, f"`{path}` names no inventory row ({group}/{cls}/{name})"
    return cora_rows.key_of(group, cls, name), None


# ----------------------------------------------------------------------------- what the tags say

def scan(root, groups, ledger=None):
    """`(evidence, problems)`: per row key the files `{source, cpp, py, property, oracle}`, and the
    problems of every tag."""
    evidence, problems = {}, []

    # one tag adds one kind of evidence to one row
    def add(key, kind, file):
        evidence.setdefault(key, {}).setdefault(kind, []).append(file.relative_to(root).as_posix())

    for file, source in [(f, True) for f in source_files(root)] + [(f, False) for f in test_files(root)]:
        where = file.relative_to(root).as_posix()
        for kind, path, number in tags_of(root, file, source):
            # the tag names a row, or says why it cannot
            key, error = resolve(path, groups, ledger)
            if error:
                problems.append(f"{where}:{number}: {error}")
            elif source and kind not in ("CORA", "CORA.cpp"):
                problems.append(f"{where}:{number}: `{kind}:` belongs in a test, a source says `CORA:`")
            elif kind == "CORA.cpp" and not (key or "").startswith(LEDGER_PREFIX):
                problems.append(f"{where}:{number}: `CORA.cpp:` names a row of the ledger (`coracpp/...`), "
                                "not a CORA file")
            elif kind == "CORA" and (key or "").startswith(LEDGER_PREFIX):
                problems.append(f"{where}:{number}: `CORA:` names a CORA file; a row of the ledger is named by "
                                "`CORA.cpp:`")
            elif not source and key:
                # a test: the languages and the strength of its evidence
                problems.extend(check_test_tag(root, file, kind, number))
                add(key, "cpp" if file.suffix == ".cpp" else "py", file)
                if kind in ("PROPERTY", "ORACLE"):
                    add(key, kind.lower(), file)
                elif is_inexact_oracle_test(root, file):
                    add(key, "property", file)  # against CORALean, but not bit-exact
            elif key:
                add(key, "source", file)
    return evidence, problems


def is_inexact_oracle_test(root, file):
    """Whether a test compares with CORALean by tolerance or containment: `*_agreement`,
    `*_enclosure` or `*_bound` in a folder `oracle/` (CMake labels it unit, not oracle)."""
    return "/oracle/" in "/" + file.relative_to(root).as_posix() and bool(INEXACT_TEST.search(file.stem))


def check_test_tag(root, file, kind, number):
    """The conditions a PROPERTY or ORACLE tag puts on its test file."""
    where = f"{file.relative_to(root).as_posix()}:{number}"
    text = "\n".join(read(file))
    if kind == "PROPERTY" and not SEED.search(text):
        return [f"{where}: a PROPERTY test draws its inputs from a fixed seed (`Rng rng(4)`, "
                "`manual_seed(4)`, `default_rng(4)`): none found"]
    if kind == "ORACLE" and "/oracle/" not in "/" + file.relative_to(root).as_posix() \
            and not file.name.startswith("test_lean"):
        return [f"{where}: an ORACLE test is in a folder `oracle/` or named `test_lean*`"]
    if kind == "ORACLE" and INEXACT_TEST.search(file.stem):
        return [f"{where}: an ORACLE test is bit-exact at nearest; `*_agreement`, `*_enclosure` and `*_bound` "
                "tests compare in another order or by enclosure"]
    if kind == "ORACLE" and not (ORACLE_HELPER.search(text) and ORACLE_SKIP.search(text)):
        return [f"{where}: an ORACLE test uses the helper `oracle_testing` and skips without an oracle "
                "(`test::oracle::available()` in C++, `@needs_oracle` in Python)"]
    return []


def untagged_operations(root, conv):
    """The files that have neither a CORA tag nor a `CORA.cpp only:` reason: the public operations,
    the class headers and every implementation file of src/ (the private steps among them, which the
    report of the benchmarks can only see through their tags)."""
    out = []
    for file in source_files(root):
        where = file.relative_to(root).as_posix()
        implementation = where.startswith("src/") and where.endswith(".cpp")
        if (implementation or conv.needs_cora_tag_file(where)) and not tags_of(root, file, True) and not has_only(file):
            out.append(f"{where}: names no CORA file: `// CORA: <path>.m` or `// CORA.cpp only: <reason>`")
    return out


# the section of out-of-scope.md with the rows that CORA.cpp implements and CORALean will not formalize
APART = "## Not comparable with CORALean"


def ledger_of(root, groups, section=None):
    """`({row key: reason}, problems)` of docs/coverage/out-of-scope.md: the first table (the ledger), or
    the table under the heading `section`."""
    keys = {cora_rows.key_of(*row) for row in rows_of(groups)}
    ledger, problems, inside = {}, [], section is None
    path = root / FOLDER / "out-of-scope.md"
    for number, line in enumerate(read(path) if path.is_file() else [], 1):
        # a heading opens the section it names and closes every other
        if line.startswith("## "):
            inside = line.strip() == section
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("| `") else []
        if not cells or not inside:
            continue
        key, reason = cells[0].strip("`"), " ".join(cells[1:]).strip()
        where = f"{FOLDER}/out-of-scope.md:{number}"
        if key not in keys:
            problems.append(f"{where}: `{key}` is no CORA row (group/class/method)")
        elif key in ledger:
            problems.append(f"{where}: `{key}` is listed twice")
        elif not reason:
            problems.append(f"{where}: `{key}` needs a reason")
        else:
            ledger[key] = reason
    return ledger, problems


def apart_problems(evidence, ledger, apart):
    """A row not comparable with CORALean is one that a source tags, and is not in the ledger too."""
    return [f"{FOLDER}/out-of-scope.md: `{k}` is not implemented (no source tags it): "
            f"it belongs in the first table" for k in apart if not evidence.get(k, {}).get("source")] + \
           [f"{FOLDER}/out-of-scope.md: `{k}` is in both tables" for k in apart if k in ledger]


def certified_evidence(evidence, certificates):
    """`(evidence, warnings)`: the ORACLE files of each row kept only if certificates.json certifies that row's
    operations of the test (the evidence unchanged without the file, as in a tree that has none); an ORACLE test
    it does not list warns. `rounded` holds those of the files that certify in the kind `rounded`."""
    tests = certificates.get("tests")
    if tests is None:
        return evidence, []
    out, unknown = {}, set()
    for key, have in evidence.items():
        have = dict(have)
        unknown.update(f for f in have.get("oracle", []) if f not in tests)
        # the operations that the row's method names, or else all the test's
        have["oracle"] = [f for f in have.get("oracle", []) if f in tests and
                          tests[f].get("rows", {}).get(key, {}).get("certified", tests[f].get("certified"))]
        kinds = {f: tests[f].get("rows", {}).get(key, {}).get("kind", ROUNDED) for f in have["oracle"]}
        # the tests by the kind of their certificate
        have["rounded"] = [f for f in kinds if kinds[f] == ROUNDED]
        have["reals"] = [f for f in kinds if kinds[f] == "reals"]
        if not REALS_COUNT:
            have["oracle"] = [f for f in kinds if kinds[f] != "reals"]
        out[key] = have
    return out, [f"{f}: an ORACLE test that {FOLDER}/{CERTIFICATES} does not list: its rows are not certified "
                 "until the inventory names its operations" for f in sorted(unknown)]


def certificates_page(certificates):
    """docs/coverage/certificates.md: every oracle operation, its CORALean definition and theorem, or the gap."""
    ops = certificates.get("operations", {})
    tally = {s: sum(e["status"] == s for e in ops.values())
             for s in ("proven", "trivial", "conditional", "unproven") + EXTENDED}
    tests = certificates.get("tests", {})
    lines = ["# Certificates: the CORALean theorems behind the oracle operations", "",
             f"Generated by `scripts/coverage/coverage.py` from `{CERTIFICATES}` (written by "
             f"`scripts/coverage/certificates.py`, CORALean "
             f"{certificates.get('coralean_commit', 'unknown')[:9]}); never edited by hand. "
             f"{certificates.get('rule', '')}", "",
             f"{len(ops)} operations: {tally['proven']} proven, {tally['trivial']} with nothing to prove, "
             f"{tally['conditional']} conditional on a hypothesis no proof discharges, {tally['unproven']} unproven. "
             f"{sum(t['certified'] for t in tests.values())} of {len(tests)} ORACLE tests call only certified "
             "operations. The operations of the extended certificates ([the rule](README.md)) stand in "
             "tables of their own below.", "",
             "| Operation | Status | CORALean definition | Theorem, or what is missing | Rows |",
             "|---|---|---|---|---|"]
    for op, e in ops.items():
        if e["status"] not in EXTENDED:
            lean, why, rows = certificate_cells(e)
            lines.append(f"| `{op}` | {e['status']} | {lean} | {why} | {rows} |")
    # one table per extended kind, with the reason of each operation
    for kind, title in EXTENDED_TITLES.items():
        lines += ["", f"## Kind `{kind}`: {title}", "", f"{tally[kind]} operations.", "",
                  "| Operation | CORALean definition | Theorem | Why only this kind | Rows |", "|---|---|---|---|---|"]
        for op, e in ops.items():
            if e["status"] == kind:
                lean, why, rows = certificate_cells(e)
                lines.append(f"| `{op}` | {lean} | {why} | {e.get('note', '-').replace('|', '/')} | {rows} |")
    return "\n".join(lines) + "\n"


def certificate_cells(e):
    """The cells of an operation: its definitions, theorems (or what is missing) and rows."""
    lean = ", ".join(f"`{d}`" for d in e.get("lean", [])[:4]) or "-"
    why = "; ".join(f"`{t['name']}` ({t['states']})" for t in e.get("theorems", [])[:3]) or e.get("note", "-")
    rows = ", ".join(f"`{r}`" for r in e.get("rows", [])[:3]) + (" ..." if len(e.get("rows", [])) > 3 else "")
    return lean, why.replace("|", "/"), rows or "-"


def extended_rows(status, evidence, ledger):
    """`{row: status}` of the rows at `oracle` by extended certificates only: the status that the row has under
    the kind `rounded` alone."""
    out = {}
    for key, state in status.items():
        have = evidence.get(key, {})
        if state == "oracle" and "rounded" in have and not have["rounded"]:
            out[key] = status_of(key, {key: {**have, "oracle": []}}, ledger)
    return out


def waiting_rows(status, evidence):
    """The rows that would be `oracle` if the certificates of the kind `reals` counted."""
    return [k for k, state in status.items() if state not in ("oracle", OUT) and evidence.get(k, {}).get("reals")]


def strict_status(data):
    """The rows of a status.json under the kind `rounded` alone."""
    return {**data.get("rows", {}), **{k: v["strict"] for k, v in data.get("extended", {}).items()}}


def row_kinds(status, evidence, certificates):
    """`{row: kind}` of the rows at `oracle`: `rounded` if a test certifies it so, else the strongest of the
    extended kinds of its tests."""
    out, tests = {}, (certificates or {}).get("tests", {})
    for key, state in status.items():
        if state != "oracle":
            continue
        kinds = {tests.get(f, {}).get("rows", {}).get(key, {}).get("kind", ROUNDED)
                 for f in evidence.get(key, {}).get("oracle", [])}
        out[key] = next(k for k in (ROUNDED,) + EXTENDED[::-1] if k in kinds or not kinds)
    return out


def mark_problems(root, groups, ledger, certificates):
    """An extended certificate without its mark: each ORACLE test that certifies a row in an extended kind
    says so on the row's tag line, and no tag says a kind that the test does not certify."""
    out = []
    for name, test in sorted((certificates or {}).get("tests", {}).items()):
        if not (root / name).is_file():
            continue
        for kind, path, number in tags_of(root, root / name, False):
            if kind != "ORACLE":
                continue
            key = resolve(path, groups, ledger)[0]
            found = TAG.match(read(root / name)[number - 1]).group(3)
            expected = test.get("rows", {}).get(key, {}).get("kind", ROUNDED)
            if expected != ROUNDED and found != expected:
                out.append(f"{name}:{number}: `{key}` is certified in the kind `{expected}` only: mark the tag "
                           f"`// ORACLE: {path} [{expected}]`")
            elif expected == ROUNDED and found not in (None, ROUNDED):
                out.append(f"{name}:{number}: the tag says `[{found}]`, but the certificate of `{key}` is not of "
                           "that kind: remove the mark")
    return out


def kind_counts(data):
    """`{kind: rows}` of the public functions of CORA at `oracle`."""
    public = [k for k in cora_status(data.get("rows", {})) if not cora_rows.is_private(k)
              and data["rows"][k] == "oracle"]
    kinds = [data.get("extended", {}).get(k, {}).get("kind", ROUNDED) for k in public]
    return {k: kinds.count(k) for k in (ROUNDED,) + EXTENDED}


def certified_share(data):
    """`(counted, rounded alone, in scope, at the reals)`: the public functions of CORA at `oracle` (panel (a)
    of the status figure), and those that would be with theorems at the reals."""
    def public(rows):
        return [s for k, s in cora_status(rows).items() if not cora_rows.is_private(k)]
    every, strict = public(data.get("rows", {})), public(strict_status(data))
    waiting = sum(not cora_rows.is_private(k) for k in cora_status(dict.fromkeys(data.get("at_reals", []), 0)))
    return every.count("oracle"), strict.count("oracle"), len(every) - every.count(OUT), waiting


def status_of(key, evidence, ledger):
    """The status of a row: todo, untested, ported, property, oracle or out-of-scope."""
    if key in ledger:
        return OUT
    have = evidence.get(key, {})
    if not have.get("source"):
        return "todo"
    # a private function of CORA and an algorithm of CORA.cpp's ledger have no Python API: a C++ test is all there is
    if not (have.get("cpp") and (have.get("py") or not has_python_api(key))):
        return "untested"
    return "oracle" if have.get("oracle") else "property" if have.get("property") else "ported"


def has_python_api(key):
    """Whether the row is public in Python too: private functions of CORA (`priv_*`) and the rows of
    CORA.cpp's ledger are called from C++ only (the Python tests bind, they do not test the algorithms)."""
    return not (cora_rows.is_private(key) or key.startswith(LEDGER_PREFIX))


def statuses(groups, evidence, ledger, algorithms=()):
    """The status of every CORA row, then of every row of CORA.cpp's ledger of algorithms."""
    out = {cora_rows.key_of(*row): status_of(cora_rows.key_of(*row), evidence, ledger)
           for row in rows_of(groups)}
    out.update({key: status_of(key, evidence, {}) for key in sorted(algorithms)})
    return out


def cora_status(status):
    """The statuses of the CORA rows: those of the ledger of CORA.cpp's own algorithms left out."""
    return {k: v for k, v in status.items() if not k.startswith(LEDGER_PREFIX)}


def is_constructor(key):
    """Whether the row `group/class/method` is the constructor of its class (the method is named as
    the class): no operation of CORALean constructs a set, so the oracle has nothing to compare."""
    parts = key.split("/")
    return len(parts) == 3 and parts[2] == parts[1]


def oracle_debt(status, lean, apart=()):
    """The rows that are ported or property while CORALean has them, except the rows `apart`
    (not comparable with CORALean: there is nothing to compare, so they are no debt) and the
    constructors, which are no debt either until a test compares the construction (then `oracle`)."""
    return sorted(k for k, s in status.items()
                  if s in ("ported", "property") and k not in apart and not is_constructor(k)
                  and lean.get(k, {}).get("status") in LEAN_HAS)


# ----------------------------------------------------------------- CORA.cpp's own algorithms

def algorithms_of(root):
    """`(rows, excluded, problems)` of docs/coverage/coracpp-algorithms.json: `rows` is
    `{key: {"description", "cora"?}}`, `excluded` the list of `{"kind", "reason", "paths",
    "whatever_tags"?}`; with `whatever_tags` a file of the kind is not counted even if it has tags."""
    path = Path(root) / FOLDER / LEDGER_FILE
    where, problems = f"{FOLDER}/{LEDGER_FILE}", []
    if not path.is_file():
        return {}, [], []
    data = load_json(path)
    rows, excluded = data.get("rows", {}), data.get("excluded", [])
    for key, row in rows.items():
        parts = key.split("/")
        if len(parts) != 3 or parts[0] != LEDGER_PREFIX.rstrip("/") or not all(parts):
            problems.append(f"{where}: `{key}` is no key `coracpp/<area>/<name>`")
        if not str(row.get("description", "")).strip() or "\n" in row.get("description", ""):
            problems.append(f"{where}: `{key}` needs a one-line description")
        if not isinstance(row.get("cora", []), list):
            problems.append(f"{where}: `{key}`: `cora` is a list of CORA files")
    for entry in excluded:
        if not (entry.get("kind") and entry.get("reason") and entry.get("paths")):
            problems.append(f"{where}: an excluded entry has a kind, a reason and paths: {entry}")
    return rows, excluded, problems


def excluded_kind(path, excluded):
    """The kind of the first excluded entry whose pattern the file matches (`*` matches `/` too), or None."""
    for entry in excluded:
        if any(fnmatch.fnmatchcase(path, pattern) for pattern in entry.get("paths", [])):
            return entry["kind"]
    return None


def executed_files(root):
    """The source files that an ARCH-COMP or a VNN-COMP instance executes (the union of the measurements)."""
    out = set()
    for name in ("benchmarks.json", "vnncomp.json"):
        for entry in load_json(Path(root) / FOLDER / name).get("instances", {}).values():
            out.update(entry.get("lines", {}))
    return sorted(out)


def file_ledger(root, name):
    """The rows of CORA.cpp's ledger that the `CORA.cpp:` tags of a source file name."""
    return [path for kind, path, _ in tags_of(Path(root), Path(root) / name, True) if kind == "CORA.cpp"]


def excluded_whatever_tags(path, excluded):
    """The kind of an excluded entry with `whatever_tags` whose pattern the file matches, or None."""
    return excluded_kind(path, [entry for entry in excluded if entry.get("whatever_tags")])


def classification_problems(root, groups, rows, excluded, evidence):
    """What keeps the counted lines from being all of the algorithmic ones: an executed file that is neither tagged
    to a row nor in an excluded kind, a file that is both, a pattern that matches no file, a ledger row that no
    source names."""
    out, where = [], f"{FOLDER}/{LEDGER_FILE}"
    # every executed file is tagged to a row, or in an excluded kind, and not both
    executed = [name for name in executed_files(root) if (Path(root) / name).is_file()]
    for name in executed:
        # the rows that the tags of the file name: CORA files, then the ledger
        keys = [key for kind, path, _ in tags_of(Path(root), Path(root) / name, True) if kind == "CORA"
                for key, error in [resolve(path, groups)] if key and not error]
        keys += file_ledger(root, name)
        kind = excluded_kind(name, excluded)
        # neither, or both, fails
        if not keys and not kind:
            out.append(f"{name}: executed by an instance, but tagged to no row (`// CORA: <path>.m`, "
                       f"`// CORA.cpp: coracpp/<area>/<name>`) and in no excluded kind of {where}")
        elif keys and kind and not excluded_whatever_tags(name, excluded):
            out.append(f"{name}: is in the excluded kind `{kind}` of {where} and tagged to a row")
    # a pattern that matches no source is stale
    if excluded:
        tracked = [p.relative_to(root).as_posix() for p in source_files(root)]
        for entry in excluded:
            for pattern in entry.get("paths", []):
                if not any(fnmatch.fnmatchcase(t, pattern) for t in tracked):
                    out.append(f"{where}: the pattern `{pattern}` of `{entry['kind']}` matches no source file")
    out += [f"{where}: `{key}` is tagged by no source (`// CORA.cpp: {key}`)"
            for key in sorted(rows) if not evidence.get(key, {}).get("source")]
    return out


def property_problems(root, groups, status, excluded):
    """The rows below `property` that a file names which an ARCH-COMP or a VNN-COMP instance executes: every
    line that the instances run is tested on random inputs or against CORALean."""
    out, seen = [], set()
    for name in executed_files(root):
        if not (Path(root) / name).is_file() or excluded_whatever_tags(name, excluded):
            continue
        keys = [key for kind, path, _ in tags_of(Path(root), Path(root) / name, True) if kind == "CORA"
                for key, error in [resolve(path, groups)] if key and not error]
        for key in keys + file_ledger(root, name):
            state = status.get(key, "todo")
            if state not in ("property", "oracle", OUT) and key not in seen:
                seen.add(key)
                out.append(f"{key}: {state}, but an ARCH-COMP or VNN-COMP instance executes {name}: give it a "
                           "test with `PROPERTY:` (random inputs, fixed seeds) or `ORACLE:`")
    return out


# -------------------------------------------------------------------------------- the suggestions

def suggestions_of(root):
    """The entries `suggestions` of docs/coverage/coracpp-algorithms.json: `[{"rows", "files", "reason", and
    "checked_by" or "affects" with "evaluation", and
    "while" if the check has a condition}]`, the code that other code checks (docs/coverage/README.md)."""
    return load_json(Path(root) / FOLDER / LEDGER_FILE).get("suggestions", [])


def suggestion_files(root):
    """The files whose lines are suggestions: counted apart in panel (b)."""
    return {name for entry in suggestions_of(root) for name in entry.get("files", [])}


def has_theorem(key, evidence, certificates):
    """Whether an ORACLE test of the row calls a proven operation that names its theorem (`evidence` as
    certified_evidence leaves it: a row whose operations only have nothing to prove is no check)."""
    tests, ops = certificates.get("tests", {}), certificates.get("operations", {})
    for file in evidence.get(key, {}).get("oracle", []):
        test = tests.get(file, {})
        for op in test.get("rows", {}).get(key, test).get("ops", []):
            if ops.get(op, {}).get("status") == "proven" and ops[op].get("theorems"):
                return True
    return False


def suggestion_problems(root, groups, entries, status, evidence, certificates):
    """What keeps a suggestion from leaving the count: a missing field, a row below `property`, a check that is
    missing or not certified, a listed file that carries a row that is no suggestion."""
    out, where = [], f"{FOLDER}/{LEDGER_FILE}"
    suggested = {key for entry in entries for key in entry.get("rows", [])}
    files = {name for entry in entries for name in entry.get("files", [])}
    for entry in entries:
        rows, names = entry.get("rows", []), entry.get("files", [])
        if not (rows and names and str(entry.get("reason", "")).strip()):
            out.append(f"{where}: a suggestion has rows, files and a reason: {entry}")
            continue
        # every row is property tested
        for key in rows:
            state = status.get(key)
            if state is None:
                out.append(f"{where}: the suggestion `{key}` is no row")
            elif state not in ("property", "oracle"):
                out.append(f"{where}: the suggestion `{key}` is `{state}`: a suggestion is property tested "
                           "(`// PROPERTY:`)")
        out += check_problems(root, entry, suggested, files, status, evidence, certificates)
        # the listed files carry these rows and no other
        for name in names:
            path = Path(root) / name
            if not path.is_file():
                out.append(f"{where}: the suggestion file {name} does not exist")
                continue
            keys = {resolve(tag, groups)[0] for kind, tag, _ in tags_of(Path(root), path, True)
                    if kind in ("CORA", "CORA.cpp")} - {None}
            for key in sorted(keys - suggested):
                out.append(f"{name}: is listed as a suggestion in {where} and carries `{key}`, which is none: "
                           "separate the code")
            if not keys & set(rows):
                out.append(f"{name}: is listed as a suggestion in {where} and carries none of its rows")
    return out


def check_problems(root, entry, suggested, files, status, evidence, certificates):
    """What is wrong with the check of a suggestion: `checked_by`, a certified row that is no suggestion itself, or
    `affects: falsified` with the evaluation of the counterexample."""
    where, name = f"{FOLDER}/{LEDGER_FILE}", f"the suggestion `{entry['rows'][0]}`"
    if "affects" in entry:
        # no theorem is needed for a counterexample: the evaluation at the point is the check
        evaluation = entry.get("evaluation", {})
        file, function = evaluation.get("file", ""), evaluation.get("function", "")
        if entry["affects"] != "falsified" or "checked_by" in entry:
            return [f"{where}: {name}: `affects` is `falsified`, without `checked_by`"]
        if not (file and function):
            return [f"{where}: {name} affects `falsified` and names no `evaluation` (`file` and `function`)"]
        path = Path(root) / file
        if file in files or not path.is_file() or f"{function}(" not in path.read_text(encoding="utf-8"):
            return [f"{where}: {name}: the evaluation `{function}` is not in {file}, or is a suggestion itself"]
        return []
    key = entry.get("checked_by")
    if not key:
        return [f"{where}: {name} names no `checked_by` (or `affects: falsified` with its `evaluation`)"]
    if key in suggested:
        return [f"{where}: {name} is checked by `{key}`, a suggestion itself"]
    if status.get(key) != "oracle" or not has_theorem(key, evidence, certificates):
        return [f"{where}: {name} is checked by `{key}`, which is not certified (`{status.get(key)}`): "
                "`oracle` with a theorem"]
    return []


def suggestions_section(entries, status):
    """The table of the suggestions, for docs/coverage/coracpp-algorithms.md."""
    lines = ["", "## Suggestions", "",
             "Code whose answers other code checks: it needs no proof, is property tested, and its lines have a number "
             "of their own beside panel (b) (see [the rule](README.md)).", "",
             "| Rows | Status | Files | Checked by | Why |", "|---|---|---|---|---|"]
    for entry in entries:
        check = f"`{entry['checked_by']}`" if "checked_by" in entry else \
            f"affects FALSIFIED only: `{entry['evaluation']['function']}` (`{Path(entry['evaluation']['file']).name}`)"
        check += f", while {entry['while']}" if "while" in entry else ""
        lines.append(f"| {', '.join(f'`{k}`' for k in entry['rows'])} | "
                     f"{', '.join(status[k] for k in entry['rows'])} | "
                     f"{', '.join(f'`{Path(f).name}`' for f in entry['files'])} | {check} | {entry['reason']} |")
    return "\n".join(lines) + "\n"


def algorithms_page(rows, status, evidence):
    """docs/coverage/coracpp-algorithms.md: the ledger with the status of each row and its files."""
    lines = ["# CORA.cpp's own algorithms and solvers", "",
             "Generated by `scripts/coverage/coverage.py` from `coracpp-algorithms.json` and the tags of the tree; "
             "never edited by hand. A row is an algorithm or a solver that the ARCH-COMP and VNN-COMP instances run "
             "and that has no CORA function of its own (a piece of a CORA function is tagged `// CORA:` instead). "
             "Its status is that of a CORA row (see [the statuses](README.md)); a file names its row with "
             "`// CORA.cpp: <key>`, a test with `// CORA.cpp:`, `// PROPERTY:` or `// ORACLE:`.", "",
             "| Row | Status | What it is | CORA | Files |", "|---|---|---|---|---|"]
    for key in sorted(rows):
        files = sorted(set(evidence.get(key, {}).get("source", [])))
        cora = ", ".join(f"`{Path(c).name}`" for c in rows[key].get("cora", [])) or "-"
        lines.append(f"| `{key}` | {status[key]} | {rows[key]['description']} | {cora} | "
                     f"{', '.join(f'`{Path(f).name}`' for f in files) or '-'} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------- the python names

CLASS_RE = re.compile(r'py::class_<([\w:]+)(?:,\s*([\w:]+))?[^>]*>\(\s*m,\s*"(\w+)"')

DEF_RE = re.compile(r'\bm\.def\(\s*"(\w+)"|\.(?:def|def_static|def_property_readonly|def_property|'
                    r'def_readonly|def_readwrite)\(\s*"(\w+)"')


def python_names(root):
    """`({class: {name}}, {class: base}, {module-level name})` of the pybind11 bindings."""
    path = root / "src" / "global" / "python" / "bindings.cpp"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    oracle_aliases = set(re.findall(r"\busing\s+(\w+)\s*=\s*lean::", text))  # cora.lean's classes
    members, bases, module, current, cpp = {}, {}, set(), None, {}
    events = sorted([(m.start(), "class", m) for m in CLASS_RE.finditer(text)]
                    + [(m.start(), "def", m) for m in DEF_RE.finditer(text)], key=lambda e: e[0])
    for _, kind, m in events:
        if kind == "class" and ("::" in m.group(1) or m.group(1) in oracle_aliases):
            current = None  # a class of another namespace (cora.lean) has its own names
        elif kind == "class":
            current = m.group(3)
            cpp[m.group(1)] = current
            members[current] = set()
            if m.group(2):
                bases[current] = m.group(2)
        elif m.group(1):
            module.add(m.group(1))
            current = None
        elif current:
            members[current].add(m.group(2))
    return members, {c: cpp.get(b) for c, b in bases.items() if cpp.get(b)}, module


def python_name(file, names):
    """The Python name of what a source file implements, or None."""
    members, bases, module = names
    path = Path(file)
    stem, folder = path.stem, path.parent.name
    cls = "".join(w.capitalize() for w in folder.split("_"))
    if stem == folder and cls in members:
        return f"cora.{cls}"
    owner = cls
    while owner in members:
        if stem in members[owner]:
            return f"cora.{cls}.{stem}"
        owner = bases.get(owner)
    return f"cora.{stem}" if stem in module else None


# ------------------------------------------------------------------------------- the tables

def percent(part, whole):
    return f"{100 * part / whole:.0f}%" if whole else "-"


def counts(keys, status, lean, apart=()):
    """`{status: n, 'rows': n, 'debt': n}` of some rows."""
    out = {s: sum(status[k] == s for k in keys) for s in STATUSES + (OUT,)}
    out["rows"] = len(keys)
    out["debt"] = len(oracle_debt({k: status[k] for k in keys}, lean, apart))
    return out


HEAD = "| {} | CORA methods | todo | untested | ported | property | oracle | out of scope | oracle debt |"


def count_cells(c):
    return (f"{c['rows']} | {c['todo']} | {c['untested']} | {c['ported']} | {c['property']} | "
            f"{c['oracle']} | {c[OUT]} | {c['debt']}")


def group_table(groups, status, lean, link=None, apart=()):
    """The totals per group as a markdown table, with the share of CORA.cpp's rows."""
    lines = [HEAD.format("Group"), "|---|" + "---|" * 8]
    for g in GROUP_ORDER:
        keys = [cora_rows.key_of(*r) for r in rows_of({g: groups.get(g, {})})]
        lines.append(f"| {link(g) if link else g} | {count_cells(counts(keys, status, lean, apart))} |")
    total = counts(list(cora_status(status)), status, lean, apart)
    lines.append(f"| **all** | {count_cells(total)} |")
    due = total["rows"] - total[OUT]
    lines.append("")
    lines.append(f"{percent(due - total['todo'], due)} of the {due} CORA methods in scope have a source, "
                 f"{percent(due - total['todo'] - total['untested'], due)} are tested in C++ and Python, "
                 f"{percent(total['oracle'], due)} are checked against CORALean; "
                 f"oracle debt {total['debt']}.")
    return "\n".join(lines) + "\n"


def class_tables(groups, status, lean, apart=()):
    lines = [HEAD.format("Class"), "|---|" + "---|" * 8]
    for g in GROUP_ORDER:
        for c in groups.get(g, {}):
            keys = [cora_rows.key_of(g, c, m) for m in groups[g][c]]
            lines.append(f"| [{g}/{c}]({g}/{c}.md) | {count_cells(counts(keys, status, lean, apart))} |")
    return "\n".join(lines) + "\n"


# one page per class: its methods with their statuses
def class_page(group, cls, groups, status, evidence, lean, names, kinds):
    depth = "../../../"
    lines = [f"# {group}/{cls}", "",
             f"CORA methods of `{group}/{cls}`; generated by `scripts/coverage/coverage.py`, see "
             "[the statuses](../README.md).", "",
             "| Method | CORA.cpp | C++ | Python | CORALean | Certificate |", "|---|---|---|---|---|---|"]
    for m in groups[group][cls]:
        key = cora_rows.key_of(group, cls, m)
        sources = sorted(set(evidence.get(key, {}).get("source", [])))
        cpp = ", ".join(f"[{Path(s).name}]({depth}{s})" for s in sources) or "-"
        py = sorted({n for n in (python_name(s, names) for s in sources) if n})
        lines.append(f"| `{m}` | {status[key]} | {cpp} | {', '.join(f'`{p}`' for p in py) or '-'} "
                     f"| {lean.get(key, {}).get('status', '-')} | {kinds.get(key, '-')} |")
    return "\n".join(lines) + "\n"


def generate(root, inventory, lean, evidence, ledger, names, algorithms=None):
    """Every generated file, `{relative path: text}`, and the statuses."""
    groups, algorithms = inventory["groups"], algorithms or {}
    status = statuses(groups, evidence, ledger, algorithms)
    files = {}
    commit = inventory.get("cora_commit", "unknown")[:7]
    files[f"{FOLDER}/README.md"] = HEADER.replace("{commit}", f"CORA commit {commit}")
    kinds = row_kinds(status, evidence, load_json(root / FOLDER / CERTIFICATES))
    for g in GROUP_ORDER:
        for c in groups.get(g, {}):
            files[f"{FOLDER}/{g}/{c}.md"] = class_page(g, c, groups, status, evidence, lean, names, kinds)
    extended = extended_rows(status, evidence, ledger)
    files[f"{FOLDER}/status.json"] = status_text(
        inventory, status, {k: {"kind": kinds[k], "strict": v} for k, v in extended.items()},
        waiting_rows(status, evidence))
    if algorithms:
        files[f"{FOLDER}/coracpp-algorithms.md"] = algorithms_page(algorithms, status, evidence)
        # the suggestions; with a problem nothing is written, so an incomplete entry only needs to be left out
        entries = suggestions_of(root)
        if entries and not suggestion_problems(root, groups, entries, status, evidence,
                                               load_json(root / FOLDER / CERTIFICATES)):
            files[f"{FOLDER}/coracpp-algorithms.md"] += suggestions_section(entries, status)
    certificates = load_json(root / FOLDER / CERTIFICATES)
    if certificates:
        files[f"{FOLDER}/certificates.md"] = certificates_page(certificates)
        decisions = load_json(root / FOLDER / "certificates-decisions.json")
        files[proof_table.TABLE] = proof_table.render(root, certificates, decisions, tagged_sources(root, groups))
    return files, status


def tagged_sources(root, groups):
    """`{file: [row]}`: the rows that the tags of each file of src/ and include/ name."""
    out = {}
    for file in source_files(root):
        keys = {resolve(path, groups)[0] for _, path, _ in tags_of(root, file, True)}
        if keys - {None}:
            out[file.relative_to(root).as_posix()] = sorted(keys - {None})
    return out


def status_text(inventory, status, extended=None, waiting=()):
    def entries(items):
        return ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in items.items())
    more = f',\n "extended": {{\n{entries(extended)}\n }}' if extended else ""
    if waiting:
        more += f',\n "at_reals": {json.dumps(list(waiting))}'
    return (f'{{\n "cora_commit": {json.dumps(inventory.get("cora_commit", "unknown"))},\n'
            f' "rows": {{\n{entries(status)}\n }}{more}\n}}\n')


def summary(groups, status, lean, apart=()):
    """The totals per group and per class, as markdown."""
    return ("## Coverage\n\n" + group_table(groups, status, lean, apart=apart) + "\n"
            + class_tables(groups, status, lean, apart))


# ------------------------------------------------------------------------------- the checks

def compare(root, expected, problems):
    """Every generated file is on disk as expected, and nothing else is in the generated folders."""
    stale = [name for name, text in expected.items()
             if not (root / name).is_file() or (root / name).read_text(encoding="utf-8") != text]
    folder = root / FOLDER
    extra = [p.relative_to(root).as_posix() for p in sorted(folder.glob("*/*.md"))
             if p.relative_to(root).as_posix() not in expected] if folder.is_dir() else []
    if stale or extra:
        shown = ", ".join((stale + extra)[:4]) + (" ..." if len(stale + extra) > 4 else "")
        problems.append(f"generated files out of date ({len(stale)} stale, {len(extra)} unexpected: "
                        f"{shown}); rerun `python scripts/coverage/coverage.py`")


def ratchet(status, committed, lean, accept_drop, accept_debt, apart=()):
    """`(problems, warnings)` of the status against the committed one: no drop, no new oracle debt."""
    problems, warnings = [], []
    rows = committed.get("rows", {})
    for key, old in rows.items():
        new = status.get(key)
        if new is None or RANK[new] >= RANK.get(old, 0):
            continue
        message = f"{key}: {old} -> {new}"
        if key in accept_drop:
            warnings.append(f"{message}: drop accepted")
        else:
            problems.append(f"{message}: coverage may only go up; if the drop is intended, run "
                            f"`python scripts/coverage/coverage.py --accept-drop {key}`")
    was = set(oracle_debt({k: v for k, v in rows.items() if k in status}, lean, apart))
    new = [k for k in oracle_debt(status, lean, apart) if k not in was]
    if new:
        shown = ", ".join(new[:4]) + (" ..." if len(new) > 4 else "")
        message = f"{len(new)} new rows of oracle debt ({shown}): {LEAN_NOT_ORACLE}"
        if accept_debt:
            warnings.append(f"{message}: accepted")
        else:
            # an oracle debt that is not accepted fails
            problems.append(f"{message}; add the ORACLE test, or run "
                            "`python scripts/coverage/coverage.py --accept-debt`")
    return problems, warnings


def run(root, check=True, accept_drop=(), accept_debt=False, cora=None):
    """Checks the tree at `root` (or rewrites its generated files); `(problems, warnings)`."""
    root = Path(root)
    inventory = load_json(root / FOLDER / "cora-inventory.json")
    if "groups" not in inventory:
        return [f"{FOLDER}/cora-inventory.json: missing; run scripts/coverage/inventory.py"], []
    groups, lean = inventory["groups"], load_json(root / FOLDER / "coralean-status.json").get("rows", {})
    algorithms, excluded, more = algorithms_of(root)
    evidence, problems = scan(root, groups, algorithms)
    # an ORACLE test certifies only with the theorems behind its operations
    evidence, uncertified = certified_evidence(evidence, load_json(root / FOLDER / CERTIFICATES))
    problems += more + untagged_operations(root, conventions())
    # the ledger, and the rows apart that CORA.cpp implements and CORALean will not formalize
    ledger, more = ledger_of(root, groups)
    apart, most = ledger_of(root, groups, APART)
    problems += more + most + apart_problems(evidence, ledger, apart)
    problems += tagged_but_out_of_scope(evidence, ledger) + tests_without_source(evidence, groups)
    problems += existence_problems(root, cora, inventory)
    if cora is not None and inventory_file.cora_commit(cora) == inventory.get("cora_commit"):
        problems += [f"{FOLDER}/{LEDGER_FILE}: `{key}` names {path}, which is no file of CORA"
                     for key, row in sorted(algorithms.items()) for path in row.get("cora", [])
                     if not (cora / path).is_file()]
    problems += classification_problems(root, groups, algorithms, excluded, evidence)
    problems += mark_problems(root, groups, algorithms, load_json(root / FOLDER / CERTIFICATES))
    # the generated files, and the statuses against the committed ones
    expected, status = generate(root, inventory, lean, evidence, ledger, python_names(root), algorithms)
    problems += suggestion_problems(root, groups, suggestions_of(root), status, evidence,
                                    load_json(root / FOLDER / CERTIFICATES))
    problems += property_problems(root, groups, status, excluded)
    committed = load_json(root / FOLDER / "status.json")
    more, warnings = ratchet(status, committed, lean, set(accept_drop), accept_debt, set(apart))
    problems += more
    warnings += uncertified
    if check:
        compare(root, expected, problems)
    if not check and not problems:
        write(root, expected)
    return problems, warnings


def tagged_but_out_of_scope(evidence, ledger):
    # an operation both implemented and listed as out of scope
    return [f"{FOLDER}/out-of-scope.md: `{k}` is implemented (a source tags it): remove it from the ledger"
            for k in ledger if evidence.get(k, {}).get("source")]


def tests_without_source(evidence, groups):
    """A test that declares a row no source implements."""
    return [f"{file}: tests `{key}`, which no source file tags (`// CORA: <path>.m`)"
            for key, have in sorted(evidence.items()) if not have.get("source")
            for file in sorted(set(have.get("cpp", []) + have.get("py", [])))]


def existence_problems(root, cora, inventory):
    """With a CORA checkout at the inventory's commit: every tag's file is there."""
    if cora is None or inventory_file.cora_commit(cora) != inventory.get("cora_commit"):
        return []
    out = []
    for file in source_files(root) + test_files(root):
        in_source = file.relative_to(root).parts[0] in ("src", "include")
        for _, path, number in tags_of(root, file, in_source):
            if path.partition(":")[0].endswith(".m") and not (cora / path.partition(":")[0]).is_file():
                out.append(f"{file.relative_to(root).as_posix()}:{number}: {path} is not a file of CORA")
    return out


def write(root, expected):
    """Writes the generated files, and removes the tables of classes that are gone."""
    for path in sorted((root / FOLDER).glob("*/*.md")):
        path.unlink()
    for name, text in expected.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
