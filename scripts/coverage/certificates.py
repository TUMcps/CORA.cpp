"""certificates - which CORALean theorem backs each oracle operation that CORA.cpp's ORACLE tests call (#641)

A bit-exact ORACLE test certifies a row only if CORALean proves the definition the oracle evaluates sound,
on the path the nearest run takes. For every operation that a test names, the script finds the handler in
`Examples/Oracle/Ops/`, the definitions it evaluates and the theorems that mention them. It never guesses
in favour of proven: a flagged operation is undecided until a reviewed override decides it, and a `proven`
override names a theorem per definition and lists the flags it checked (certificates-decisions.json). The
other kinds of certificates are those of docs/coverage/README.md. The flags:
          unmatched             no definition the handler evaluates is named like the operation
          interface             no definition found, only an interface instance
          no-theorem:<def>      no named theorem mentions the definition
          dtype:<branch>        the handler branches on the dtype
          probe:<def>           a definition it reaches branches on the rounding mode
          refusal               an arm of the handler is refused at the guaranteed dtypes

Syntax:
          python scripts/coverage/certificates.py <CORALean checkout> [--check]

Reads:
          the checkout's src/CORALean (declarations, theorems, the oracle handlers), CORA.cpp's
          src/global/oracle/*.cpp and tests/global/oracle/test_*.cpp (and their testing headers),
          docs/coverage/certificates-decisions.json

Writes:
          docs/coverage/certificates.json: the rule, the CORALean commit, per operation its status
          (proven, trivial, reals, checked, one-sided, constructor, query,
          conditional, unproven), definitions, theorems or what is
          missing, tests and rows; per test its operations and whether all are certified in some kind, and per row
          the operations it depends on, whether certified and in which kind

Checks:
          --check: the committed docs/coverage/certificates.json is what a regeneration writes. With and
          without it: a proven override without a named theorem about its definitions, a flagged operation
          without a decision, a decision that answers a flag the script does not raise, that is redundant,
          contradicts the script or names no tested operation, an operation with variants without a named default,
          an extended certificate without a theorem (a `query` needs none), a `one-sided` row without `row_limits`

Exit code:
          0 if written (or current) with no problem, else 1 with each problem.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.6
# Written:       21-December-2026
# Last update:   22-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import coverage as cov  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("coralean", help="a CORALean checkout")
    parser.add_argument("--check", action="store_true", help="compare with the committed file, write nothing")
    args = parser.parse_args()
    lean = Path(args.coralean)
    if not (lean / "src" / "CORALean" / "Examples" / "Oracle").is_dir():
        print(f"certificates: {lean} is no CORALean checkout (no src/CORALean/Examples/Oracle)")
        return 1
    # the inventory and the problems of the decisions, then the comparison or the file
    data, problems = generate(lean, REPO)
    text, out = render(data), REPO / cov.FOLDER / OUT
    for p in problems:
        print(f"certificates: {p}")
    if args.check:
        same = out.is_file() and out.read_text(encoding="utf-8") == text
        print("certificates: current" if same else f"certificates: {cov.FOLDER}/{OUT} is stale; rerun "
              "`python scripts/coverage/certificates.py <CORALean>`")
        return 0 if same and not problems else 1
    out.write_text(text, encoding="utf-8")
    print(f"certificates: wrote {cov.FOLDER}/{OUT}")
    return 1 if problems else 0


def generate(lean, repo):
    """`(inventory, problems)`: the inventory as a dict (the rule, the commit, the operations and the tests)
    and what is wrong with the decisions."""
    lean, repo = Path(lean), Path(repo)
    decisions = cov.load_json(repo / cov.FOLDER / DECISIONS)
    # 1. CORALean: the declarations, the theorems about each definition, the handlers of the oracle
    decls = index_declarations(lean / "src" / "CORALean")
    defs = {k: v for k, v in decls.items() if v["kind"] in ("def", "abbrev")}
    links, named = theorem_links(lean / "src" / "CORALean", decls, defs), by_name(decls)
    handlers = Handlers(lean / "src" / "CORALean" / "Examples", defs)
    # 2. CORA.cpp: the operations each ORACLE test calls, and the rows it tags
    known = {op for op in operation_names(repo, handlers) if handlers.find(op)}
    tests = tests_of(repo, known)
    used = sorted({op for t in tests.values() for op in t["ops"]})
    # 3. every operation classified and flagged, the decisions applied, the variants added
    ops, probes = {}, rounding_probes(decls)
    problems = unused_decisions(decisions, used) + default_problems(decisions) + doubled_keys(repo)
    reach = Reach(decls, defs, probes)
    for op in used:
        found = handlers.find(op)
        ops[op] = classify(op, found, decls, links, named, lean)
        flags, asks = flags_of(op, found, ops[op], decls, links, reach)
        problems += apply_decisions(op, ops, decisions, decls, links, flags, asks, found)
    # 4. the tests: their operations (variants by literal) and per row the ones it depends on
    rows_of = row_keys(repo)
    out_tests, excluded = {}, decisions.get("rows", {})
    tagged = {k for t in tests for k in rows_of.get(t, [])}
    problems += [f"{DECISIONS}: `rows` names `{k}`, which no ORACLE test tags: remove the entry"
                 for k in sorted(set(excluded) - tagged)]
    problems += [f"{DECISIONS}: `row_limits` names `{k}`, which no ORACLE test tags or `rows` excludes: remove it"
                 for k in sorted(decisions.get("row_limits", {})) if k not in tagged or k in excluded]
    lowered = decisions.get("row_kinds", {})
    problems += [f"{DECISIONS}: `row_kinds` names `{k}` with `{v}`: a tagged row that `rows` does not exclude, and "
                 f"one of {', '.join(EXTENDED)}" for k, v in sorted(lowered.items())
                 if k not in tagged or k in excluded or v not in EXTENDED]
    lowered = {k: v for k, v in lowered.items() if v in EXTENDED}
    for name, t in sorted(tests.items()):
        names = []
        for op in t["ops"]:
            names += variants_of(op, decisions, t["text"])
        names = sorted(names)
        rows = {k: {"ops": row_ops(k, names)} for k in rows_of.get(name, [])}
        # a test whose operations the script cannot read certifies nothing
        if rows and not names:
            problems.append(f"{name}: no operation of the oracle found in this ORACLE test")
        for key, r in rows.items():
            statuses = {ops[o]["status"] for o in r["ops"]}
            r["certified"] = key not in excluded and bool(statuses) and statuses <= set(CERTIFIED + EXTENDED)
            if r["certified"]:
                r["kind"] = next((k for k in EXTENDED if k in statuses), ROUNDED)
            # a row that relies on less than its operations prove takes the weaker kind of `row_kinds`
            if r["certified"] and key in lowered:
                r["kind"] = max(r["kind"], lowered[key], key=(ROUNDED, *EXTENDED).index)
            # which answer of a one-sided verdict is proven stands with the row
            if r.get("kind") == "one-sided" and key not in decisions.get("row_limits", {}):
                problems.append(f"{DECISIONS}: `{key}` rests on a one-sided verdict: say in `row_limits` which "
                                "answer is proven")
        out_tests[name] = {"ops": names,
                           "certified": all(ops[o]["status"] in CERTIFIED + EXTENDED for o in names),
                           "rows": rows}
    # 5. the tests and rows of each operation
    for op, e in ops.items():
        e["tests"] = sorted(f for f, t in out_tests.items() if op in t["ops"])
        e["rows"] = sorted({k for f in e["tests"] for k, r in out_tests[f]["rows"].items() if op in r["ops"]})
    return {"coralean_commit": commit_of(lean), "rule": RULE,
            "operations": {k: ops[k] for k in sorted(ops) if ops[k]["tests"]}, "tests": out_tests}, problems


def render(data):
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

REPO = HERE.parents[1]

OUT = "certificates.json"

DECISIONS = "certificates-decisions.json"

CERTIFIED = ("proven", "trivial")

# the kinds of a certificate; a row of operations of several kinds takes the first extended one of this order
ROUNDED = "rounded"
EXTENDED = ("constructor", "query", "reals", "checked", "one-sided")

RULE = ("A test certifies a row (status oracle) only if the oracle operations the row depends on are proven: the "
        "CORALean definition an operation evaluates has a theorem that it is sound (encloses, exact, inner, or a "
        "sound verdict) that names it and covers the path the nearest run takes, or the operation computes "
        "nothing to prove (trivial, reviewed). What the script cannot establish is not certified. #641 "
        "Extended certificates, counted as such and marked: `reals` (the theorem is about the "
        "definition at the reals), `checked` (the oracle checks CORA.cpp's answer up to a tolerance, and a "
        "theorem says what an accepted answer means), `one-sided` (one answer of a verdict is proven), "
        "`constructor` (the object is "
        "CORALean's own construction, and what is evaluated on it is proven), `query` (stored data read off "
        "or rearranged, compared with CORALean's answer; nothing to prove).")

# the Lean declarations: kind and name, after attributes and modifiers
DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|unsafe|nonrec|public)\s+)*"
                  r"(def|abbrev|theorem|lemma|structure|inductive|instance|class|opaque|axiom)\s+([^\s:({\[⦃]+)")

TOKEN = re.compile(r"[A-Za-z_Ͱ-Ͽᴀ-ᶿ][\w.'!?₀-ₜ]*")

# what a theorem's name says when it states a sound result, and the side facts that do not
SOUND = re.compile(r"(outer|inner|subset|superset|sound|encl|_mem|mem_|contains|exact|correct|_eq|eq_|iff|holds|"
                   r"disjoint|refine|spec|_le\b|_le_|le_|_ge|bound|valid|denot|toSet|isTrajectory|verdict|_of_|"
                   r"implies|true|false|semantics|equiv|_some|satisf|cover|union|toReal|sat_|meets|keeps|complete|"
                   r"inclusion|range|_in_|interval_|minimal|optimal|feasib|certif|sorted|perm)", re.I)

SIDE = re.compile(r"(_dim$|_length|_size|_card|numGens|order_le|_nonneg|_pos$|_ne_zero|cost|Cost|_def$|unfold|"
                  r"_apply$|_simp|hessenberg)")


# the CORALean namespaces of an oracle class, for `x.f` (dot notation) in its handlers
ALIAS = {"stl": ["STL", "Tree", "Expr"], "polytope": ["HPolytope", "VPolytope", "Polytope"],
         "stlInterval": ["STLInterval"], "rtl": ["Rtl"], "emptySet": ["EmptySet"], "fullspace": ["Fullspace"],
         "nnLayer": ["Layer", "SoundLayer", "NnLayer", "LayerRelaxation", "IntervalChain", "HeldChain",
                     "WeightNetwork", "Chain"],
         "neuralNetwork": ["NeuralNetwork", "NN", "Network", "SetBasedNet", "Layer", "SoundLayer", "IntervalChain",
                           "HeldChain", "WeightNetwork", "Chain", "GraphNet"], "global": ["Global"],
         "matZonotope": ["Zonotope", "MatZonotope"], "intervalMatrix": ["Interval", "IntervalMatrix", "MatExp"],
         "linearSys": ["LinearSys", "MatExp", "Krylov"], "taylm": ["Taylm"], "levelSet": ["LevelSet"],
         "nonlinearSys": ["NonlinearSys", "FloatModel", "FloatHessModel", "FloatThirdModel"],
         "nonlinDASys": ["NonlinDASys", "FloatModel"], "neurNetContrSys": ["NeurNetContrSys", "FloatModel"],
         "hybridAutomaton": ["HybridAutomaton", "Location", "Transition"], "location": ["Location"],
         "transition": ["Transition"], "specification": ["Specification"], "linearReset": ["LinearReset"],
         "nonlinearReset": ["NonlinearReset"], "parallelHybridAutomaton": ["ParallelHybridAutomaton"]}

# the interfaces whose instances carry the guarantee in a proof field
INTERFACES = ("Mtimes", "Reindex", "Plus", "Intersection", "MinkDiff", "LinComb", "Reduce", "LinMtimes", "Contains",
              "IsDisjoint", "IntersectStrip", "Isequal", "FullDimTest", "Enclose", "IntervalOuter", "OfInterval")

# frequent names that the handlers' parsing and printing reach, no computation of the operation
NOISE = {"Vec", "Mat", "Float.Polygon", "LinearSysDT.canonical", "LinearSysDT.reach", "LinearSysDT.canonicalFloat",
         "Float.identityMat", "Float.toRealMat", "Float.toRealVec", "Float.Interval.origin", "Float.Interval.point",
         "Float.Interval.unit", "ContSet.enclose", "Float.Zonotope.origin", "Tensor3", "TrajMat", "Float.noNaN",
         "Float.that"}

# the oracle files of codecs and plumbing, whose definitions are not followed
CODEC = {"Codec.lean", "Json.lean", "Dtype.lean", "ExactScalar.lean", "OpCommon.lean", "SetCodec.lean",
         "PolyZonotopeCodec.lean", "SignalCodec.lean", "StlCodec.lean", "WireScalars.lean", "GitInfo.lean"}

# what a handler asks of its dtype: `requireUnguaranteed` and the refusals are classified, these are flags
BRANCH = re.compile(r"\b(dops\.guaranteed|dops\.label(?=\s*[=!]=?\s)|requireNearestSolver|requireProvedDynModel|"
                    r"certifyField|elemOverride)\b")

# a definition that asks for the rounding mode: a sum rounded up compared with one, or with its rounding down
PROBE = re.compile(r"\bstrictMargin\b|\b(?:step_nearest|aux_nearest|isNearest)\b|"
                   r"\b(?:le|lt|beq)\s+\((add|sub|mul|div)Up\s+([^()]+?)\)\s*\(\1Down\s+\2\)|"
                   r"\b(?:le|lt|beq)\s+\((?:add|sub)Up\s+\(?one\b")

PLUMBING = re.compile(r"^(parse|print|show|read|field|check|natField|value|json|decode|encode|wire)")


def commit_of(lean):
    out = subprocess.run(["git", "-C", str(lean), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def strip_comments(text):
    text = re.sub(r"/-.*?-/", " ", text, flags=re.S)
    return re.sub(r"--[^\n]*", " ", text)


# ------------------------------------------------------------------------- the Lean declarations

def lean_files(root, examples=False):
    """The .lean files of a tree, sorted; `Examples/` only if asked."""
    files = sorted(root.rglob("*.lean"), key=lambda p: p.as_posix())
    return [f for f in files if examples or not f.relative_to(root).as_posix().startswith("Examples/")]


def index_declarations(root):
    """`{name: {kind, file, ns, opens, stmt}}` of every declaration outside `Examples/` (the prefix `CORALean.`
    dropped); `stmt` is a theorem's statement (up to its `:=`), a definition's signature."""
    out = {}
    for f in lean_files(root):
        rel, lines = f.relative_to(root).as_posix(), f.read_text(encoding="utf-8").split("\n")
        namespaces, opens = [], set()
        for i, line in enumerate(lines):
            # the namespaces, the sections and the opened names
            mo = re.match(r"^open\s+(.*)$", line)
            if mo and not line.endswith(" in"):
                opens |= {re.sub(r"^CORALean\.?", "", o) for o in mo.group(1).split() if o[0].isupper()} - {""}
            if re.match(r"^namespace\s+\S+", line):
                namespaces.append(("ns", line.split()[1]))
            elif re.match(r"^section\b", line):
                namespaces.append(("sec", ""))
            elif re.match(r"^end\b", line) and namespaces:
                namespaces.pop()
            m = DECL.match(line)
            if not m or (m.group(1) == "instance" and not re.match(r"^\w", m.group(2))):
                continue
            # the full name, and the statement up to the proof
            kind, prefix = m.group(1), ".".join(n for k, n in namespaces if k == "ns")
            full = re.sub(r"^(_root_\.|CORALean\.)", "", f"{prefix}.{m.group(2)}" if prefix else m.group(2))
            full = re.sub(r"^CORALean\.", "", full)
            out[full] = {"kind": "theorem" if kind == "lemma" else kind, "file": rel, "ns": prefix,
                         "opens": sorted(opens), "stmt": statement(lines, i, kind)}
            if kind in ("def", "abbrev"):
                out[full]["body"] = body_of(lines, i)
    return out


def body_of(lines, i):
    """The text of the declaration at line `i`, up to the next one, comments dropped."""
    j = i + 1
    while j < len(lines) and not DECL.match(lines[j]) and not re.match(r"^(end|namespace|section)\b", lines[j]):
        j += 1
    return strip_comments("\n".join(lines[i:j]))


def statement(lines, i, kind):
    """The statement of the declaration at line `i`: a theorem up to its `:=`, a definition up to its first."""
    buf = []
    for j in range(i, min(len(lines), i + 61)):
        line = lines[j]
        if j > i and DECL.match(line):
            break
        buf.append(line)
        if ":=" in line and not re.match(r"\s*let\b", line) and not re.search(r"\(\w+\s*:=", line):
            break
        if kind not in ("theorem", "lemma") and re.search(r"\bwhere\s*$", line):
            break
    text = re.sub(r"--[^\n]*", " ", "\n".join(buf))
    return text.rsplit(":=", 1)[0] if kind in ("theorem", "lemma") else text.split(":=")[0]


# ------------------------------------------------------------------------- names in Lean text

class Resolver:
    """The definitions a piece of Lean text names: full names, names relative to the namespaces and the
    opened ones, and `x.f` (dot notation) for a definition `C.f` of a class the context names."""

    def __init__(self, defs):
        self.defs = defs
        self.by_last = defaultdict(list)
        for k in sorted(defs):
            self.by_last[k.split(".")[-1]].append(k)

    def prefixes(self, ns, opens):
        comps = [c for c in ns.split(".") if c and c != "CORALean"]
        out = [".".join(comps[:i]) for i in range(len(comps), 0, -1)] + list(opens)
        return out + [p + "." + o for p in out[:len(comps)] for o in opens]

    def resolve(self, text, ns, opens, classes=(), loose=True):
        """The names of `text`; `loose` lets `x.f` match a class named anywhere in the text."""
        toks = {t.rstrip(".") for t in TOKEN.findall(text)}
        pre = self.prefixes(ns, opens) + list(classes)
        names = {c for p in pre for c in p.split(".")} if loose else {c.split(".")[-1] for c in classes}
        hit = set()
        for tok in sorted(toks):
            tok = re.sub(r"^CORALean\.", "", tok)
            if tok in self.defs:
                hit.add(tok)
                continue
            found = [p + "." + tok for p in pre if p and p + "." + tok in self.defs][:1]
            hit.update(found)
            if found or "." not in tok:
                continue
            # dot notation: each component after the first may be a method
            for last in tok.split(".")[1:]:
                cands = self.by_last.get(last, [])
                tiers = ([c for c in cands if c.rsplit(".", 1)[0] in pre],
                         [c for c in cands if "." in c and c.split(".")[-2] in names],
                         [c for c in cands if "." in c and c.split(".")[-2] in toks] if loose else [])
                hit.update(next((t for t in tiers if t), []))
        return hit


# ------------------------------------------------------------------------- the theorems

def theorem_links(root, decls, defs):
    """`{definition: [theorem]}`: the theorems whose statement mentions the definition, and the proof
    fields of the instances that implement it (`instance@<file>:<line>.<field>`)."""
    resolver, out = Resolver(defs), defaultdict(set)
    for t, v in sorted(decls.items()):
        if v["kind"] != "theorem" or "Counterexample" in v["file"] or "Complexity" in v["file"]:
            continue
        parts = v["stmt"].split(None, 2)
        ns = ".".join(t.split(".")[:-1]) or v["ns"]
        for d in resolver.resolve(parts[2] if len(parts) > 2 else "", ns, v["opens"]):
            out[d].add(t)
    # the proof fields of the instances: `plus zB₁ zB₂ := ZonoBundle.plus ...` with `plus_outer`
    for f in lean_files(root):
        text = f.read_text(encoding="utf-8")
        if "instance" not in text:
            continue
        # the namespace and the opened names of the file, then each instance and its fields
        rel, lines = f.relative_to(root).as_posix(), text.split("\n")
        found = re.findall(r"^namespace\s+CORALean\.?(\S*)", text, re.M)
        ns = "CORALean." + (found[-1] if found else "")
        opens = [re.sub(r"^CORALean\.?", "", o) for m in re.finditer(r"^open\s+(.*)$", text, re.M)
                 for o in m.group(1).split() if o[0].isupper()]
        for i, line in enumerate(lines):
            if not re.match(r"^(@\[[^\]]*\]\s*)?(noncomputable\s+)?instance\b", line):
                continue
            # the instance's body (the indented lines) and its fields `name ... := expr`
            j = i + 1
            while j < len(lines) and (lines[j].startswith(" ") or not lines[j].strip()):
                j += 1
            fields = {}
            for body in lines[i:j]:
                mf = re.match(r"^  (\w+)\b[^:]*?:=\s*(.*)$", body)
                if mf:
                    fields.setdefault(mf.group(1), mf.group(2))
            classes = tuple(re.findall(r"\b([A-Z]\w+)\s*\(", " ".join(lines[i:i + 3])))
            # a field with a proof field `<field>_outer` (or inner, exact, ...) links its definition
            for fld, expr in fields.items():
                proofs = [p for p in fields if p.startswith(fld + "_") and
                          re.search(r"(outer|inner|exact|sound|subset|mem|encl|contains)", p)]
                for d in resolver.resolve(expr, ns, opens, classes, loose=False) if proofs else ():
                    out[d].update(f"instance@{rel}:{i + 1}.{p}" for p in proofs)
    return {k: sorted(v) for k, v in out.items()}


def stem(name):
    """The name of a definition without its namespace and its float or CORA-order suffix, in lower case."""
    return re.sub(r"(Float|Cora|CoraFloat|Up|Down|_|₁|₂)+$", "", name.split(".")[-1]).lower()


def by_name(decls):
    """`{definition: [theorem]}` of the theorems named after a definition of their namespace (`C.f_outer`)."""
    out = defaultdict(list)
    for t, v in sorted(decls.items()):
        if v["kind"] == "theorem" and "Counterexample" not in v["file"]:
            ns, last = t.rsplit(".", 1) if "." in t else ("", t)
            for k in range(1, len(last.split("_"))):
                out[ns + "." + "_".join(last.split("_")[:k])].append(t)
    return out


def sound_theorems(d, links, named, decls):
    """The theorems about `d` (its statement mentions it, or it is named after it) that state a sound result:
    a proof field of an instance, or a name that says outer, inner, exact, sound, ... and no side fact."""
    out = []
    for t in sorted(set(links.get(d, [])) | set(named.get(d, []))):
        last = t.rsplit(".", 1)[-1]
        if t.startswith("instance@") or (not SIDE.search(last) and "Complexity" not in decls[t]["file"]
                                         and SOUND.search(last)):
            out.append(t)
    return out


def describe(t, decls):
    """A theorem as `{name, states}`: its name (`CORALean.`, or the file of a private one) and what it says."""
    last = t.rsplit(".", 1)[-1]
    rules = (("toReal", "commutes with the real definition"), ("inner", "inner approximation"),
             ("outer", "encloses (outer)"), ("encloses", "encloses"), ("exact", "exact"), ("sound", "sound verdict"),
             ("contains", "encloses (contains)"), ("subset", "encloses (subset)"), ("mem", "encloses (membership)"),
             ("cover", "the pieces cover the set"), ("sat", "preserves satisfaction"), ("eval_", "evaluates exactly"),
             ("iff", "characterizes the result"), ("eq", "equals a proven definition"), ("spec", "meets its spec"),
             ("holds", "the verdict implies the property"), ("bound", "bound holds"), ("_le", "bound holds"),
             ("value", "states the value"), ("set_", "states the set of the result"))
    states = next((v for k, v in rules if k in last.lower()), "states the result")
    if t.startswith("instance@"):
        where, field = t[len("instance@"):].rsplit(".", 1)
        return {"name": f"instance field `{field}` ({where.split(':')[0]})", "states": states}
    if last.startswith("aux_"):
        return {"name": f"{t} (private, {decls[t]['file']})", "states": states}
    return {"name": f"CORALean.{t}", "states": states}


# ------------------------------------------------------------------------- the oracle handlers

class Handlers:
    """The oracle's handlers (`Examples/`): an operation's arm and the CORALean definitions it evaluates."""

    def __init__(self, root, defs):
        self.root, self.resolver = root, Resolver({k: v for k, v in defs.items()
                                                  if "." in k or k[:1].isupper() or
                                                  (len(k) >= 6 and any(c.isupper() for c in k))})
        self.bodies, self.opens, self.cache = defaultdict(list), {}, {}
        for f in lean_files(root, examples=True):
            lines = f.read_text(encoding="utf-8").split("\n")
            self.opens[str(f)] = sorted({re.sub(r"^CORALean\.?", "", o) for line in lines
                                         for m in [re.match(r"^open\s+(.*)$", line)] if m
                                         for o in m.group(1).split() if o[0].isupper() and o != "Lean"} - {""})
            starts = [(i, m.group(2)) for i, line in enumerate(lines) for m in [DECL.match(line)] if m]
            for n, (i, name) in enumerate(starts):
                end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
                self.bodies[name].append((str(f), strip_comments("\n".join(lines[i:end]))))

    def handlers_of(self, cls):
        """The handlers that `handleOp` routes the class to."""
        if cls == "interval":
            return ["handleRandPointOp", "handleIntervalOp", "handleConversionOp"]
        if cls == "zonotope":
            return ["handleRandPointOp", "handleZonotopeOp", "handleLegacyZonotope", "handleConversionOp"]
        if not cls:
            return ["handleOp", "handleLegacyZonotope", "handleIntervalOp", "handleZonotopeOp"]
        body = self.bodies["handleClassOp"][0][1] if self.bodies.get("handleClassOp") else ""
        return re.findall(r"\bhandle\w+", arm(body, cls) or "")

    def find(self, op):
        """`{handler, file, defs, interface, unguaranteed, refused, refusal}` of an operation, or None."""
        if op not in self.cache:
            self.cache[op] = self._find(op)
        return self.cache[op]

    def _find(self, op):
        cls, _, short = op.partition(".")
        cls, short = (cls, short) if short else ("", op)
        # a conversion of the box or the zonotope: the arm of that class (the other's arms have the same names)
        name = f"handle{cls[:1].upper()}{cls[1:]}Conversion"
        listed = self.bodies.get(f"{cls}ConversionNames", [])
        if listed and re.search(f'"{short}"', listed[0][1]):
            for f, body in self.bodies.get(name, []):
                # its `if op = ...` guard, else its arm in the last match on the op (not the tuning's)
                guard = re.search(f'if op = "{short}"', body)
                text = arm(body if guard else body[max(body.rfind("match op with"), 0):], short, not guard)
                if text:
                    return self._evaluate(name, f, text, short, cls)
        # every handler reachable from the class, then its arm: explicit ones first, then a catch-all
        order, queue = [], list(self.handlers_of(cls))
        while queue:
            h = queue.pop(0)
            if h not in order:
                order.append(h)
                queue += [x for _, b in self.bodies.get(h, []) for x in re.findall(r"\bhandle\w+", b)]
        # a match on the class and the op: `| "cls", "op" =>`
        for h in order:
            for f, body in self.bodies.get(h, []):
                text = arm(body, f'{cls}", "{short}')
                if text:
                    return self._evaluate(h, f, text, short, cls)
        for default in (False, True):
            for h in order:
                for f, body in self.bodies.get(h, []):
                    if default and not (h.endswith("Op") and f'"{short}"' in Path(f).read_text(encoding="utf-8")):
                        continue
                    text = arm(body, short, default)
                    if text:
                        return self._evaluate(h, f, text, short, cls)
        return None

    def _evaluate(self, handler, file, text, short, cls):
        """What an arm evaluates, following the oracle's own helpers (narrowed to their arm of the op)."""
        texts, libs, seen = [], set(), {handler}
        classes = tuple([cls[:1].upper() + cls[1:]] + ALIAS.get(cls, []))

        # one piece of handler text: its names, and the helpers it calls
        def follow(piece, where, depth):
            texts.append(piece)
            for tok in sorted({t.rstrip(".") for t in TOKEN.findall(piece)}):
                if tok in seen or depth > 12 or PLUMBING.match(tok) or tok not in self.bodies:
                    continue
                seen.add(tok)
                cands = [c for c in self.bodies[tok] if c[0] == where] or self.bodies[tok]
                cands = [c for c in cands if Path(c[0]).name not in CODEC][:1]
                for f2, body in cands:
                    dispatch = re.search(r"match (op|name|cls) with", body)
                    narrowed = arm(body, short, bool(dispatch))
                    if narrowed is None and (dispatch or tok in ("handleOp", "handleClassOp", "handleLegacyZonotope")):
                        continue
                    follow(narrowed or body, f2, depth + 1)
            code = re.sub(r'"(?:[^"\\]|\\.)*"', interpolations, piece)  # the code, not its messages
            libs.update(self.resolver.resolve(code, "CORALean.Oracle", self.opens.get(where, []), classes, loose=False))

        follow(text, file, 0)
        refusal = sorted({re.sub(r"\\\s*\n\s*", "", m.group(1)).split(";")[0].strip() for x in texts
                          for m in re.finditer(r"not served at[^`]*`\{dops\.label\}`:\s*([^\"]*)", x)})
        return {"handler": handler, "file": Path(file).relative_to(self.root.parents[2]).as_posix(),
                "defs": sorted(libs),
                "interface": sorted({m.group(0) for x in texts for m in re.finditer(
                    r"\b(?:" + "|".join(INTERFACES) + r")\.\w+|\b(?:isDisjoint|contains)\w*(?:Outer|Box)\w*", x)}),
                "unguaranteed": any("requireUnguaranteed" in x for x in texts),
                "refused": any(re.search(r"if dops\.guaranteed then\s*\n?\s*throw", x) for x in texts),
                "refusal": refusal,
                "branches": sorted({m.group(1) for x in texts for m in BRANCH.finditer(x)})}


def interpolations(m):
    """A string literal reduced to the code it interpolates (`s!"... {x.f} ..."` gives `x.f`)."""
    return " ".join(re.findall(r"\{([^{}]*)\}", m.group(0)))


def arm(body, short, default=False):
    """The text of the match arm (or `if op = ...` block) of `"short"` in a handler, or its catch-all arm."""
    lines = body.split("\n")
    pattern = re.compile(r'^(\s*)\|\s*(?:"[^"]*"\s*\|\s*)*"' + re.escape(short) + r'"(\s*\|\s*"[^"]*")*\s*(=>|\|?\s*$)')
    guard = re.compile(r'^(\s*)(?:else\s+)?if\s+(?:op|name)\s*=\s*"' + re.escape(short) + r'"')
    for i, line in enumerate(lines):
        m = pattern.match(line) or guard.match(line)
        if m:
            return arm_text(lines, i, len(m.group(1)))
    if not default:
        return None
    # the catch-all arm at the indentation of the string arms
    top = [len(m.group(1)) for line in lines for m in [re.match(r'^(\s*)\|\s*"', line)] if m]
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)\|\s*(_|[a-z]\w*)\s*=>", line)
        if m and m.group(2) not in ("none", "some", "true", "false") and (not top or len(m.group(1)) == min(top)):
            return arm_text(lines, i, len(m.group(1)))
    return None


def arm_text(lines, i, indent):
    """The arm starting at line `i`: its pattern lines up to `=>`, then the lines indented deeper."""
    out = [lines[i]]
    while "=>" not in lines[i] and lines[i].lstrip().startswith("|") and i + 1 < len(lines):
        i += 1
        out.append(lines[i])
    for line in lines[i + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        out.append(line)
    return "\n".join(out)


# ------------------------------------------------------------------------- the classification

def classify(op, found, decls, links, named, lean):
    """`{status, lean, theorems, handler, note}` of an operation, before the reviewed decisions."""
    cls, short = op.split(".", 1) if "." in op else ("", op)
    floats = {d[6:] for d in found["defs"] if d.startswith("Float.")}
    defs = [d for d in found["defs"] if d not in NOISE and not (d.startswith("Real.") and d[5:] in floats)]
    # the definitions of the class, and among them those the operation is named after
    classes = {cls[:1].upper() + cls[1:]} | set(ALIAS.get(cls, []))
    own = [d for d in defs if classes & set(d.split(".")[:-1]) or short.lower() in d.split(".")[-1].lower()] or defs
    s = short.rstrip("_").lower()
    hit = [d for d in own if stem(d) and (stem(d) == s or stem(d).startswith(s) or
                                          (s.startswith(stem(d)) and len(stem(d)) >= 4))]
    basis = hit or own
    theorems = {d: sound_theorems(d, links, named, decls) for d in own}
    proven = [x for x in basis if theorems[x]]
    entry = {"handler": f"{found['file']}: {found['handler']}", "lean": basis, "theorems": [], "status": "unproven"}
    # the classes: served at nearest only, nothing to evaluate, all proven, a step of a proven definition
    if found["refused"]:
        entry["note"] = (f"served at nearest only: {'; '.join(found['refusal'])} (refused at guaranteed dtypes; "
                         "no theorem)")
    elif not own and found["interface"]:
        entry.update(status="proven", note="through the interface instance (" + ", ".join(found["interface"]) +
                     "), whose proof field states the guarantee")
    elif not own:
        entry.update(status="trivial", note="no CORALean definition found for the handler's result")
    elif len(proven) == len(basis) or (not hit and all(theorems[d] or step_of(d, proven, decls, lean)
                                                       for d in basis)):
        entry.update(status="proven", theorems=sorted({t for d in basis for t in theorems[d]}))
    elif not hit:
        entry["note"] = "no theorem names the definition the handler evaluates"
    else:
        entry["note"] = "no theorem about " + ", ".join(f"`{d}`" for d in basis if not theorems[d])
    # an operation whose soundness rests on an unproven model
    if found["unguaranteed"] and entry["status"] in CERTIFIED:
        entry.update(status="conditional", note="served at nearest only (requireUnguaranteed): its theorem assumes "
                     "the model `Encloses` the system, which no proof discharges for the model built from the request")
    elif found["unguaranteed"]:
        entry["note"] += "; served at nearest only (requireUnguaranteed)"
    entry["names"] = entry["theorems"]
    entry["theorems"] = [describe(t, decls) for t in entry["theorems"]]
    return entry


def step_of(d, proven, decls, lean):
    """Whether `d` is a step of a proven definition: imported by its file and named there."""
    mod = "CORALean." + decls.get(d, {}).get("file", "?").removesuffix(".lean").replace("/", ".")
    for p in proven:
        f = lean / "src" / "CORALean" / decls.get(p, {}).get("file", "?")
        text = f.read_text(encoding="utf-8") if f.is_file() else ""
        if re.search(r"import\s+" + re.escape(mod) + r"\s*$", text, re.M) and \
                re.search(r"\b" + re.escape(d.split(".")[-1]) + r"\b", text):
            return True
    return False


def rounding_probes(decls):
    """The definitions whose body asks for the rounding mode: `nearest` takes another path there."""
    return {k for k, v in decls.items() if PROBE.search(v.get("body", ""))}


class Reach:
    """The rounding probes that definitions reach through their bodies."""

    def __init__(self, decls, defs, probes):
        self.decls, self.probes, self.cache = decls, probes, {}
        self.resolver = Resolver(defs)

    def calls(self, d):
        if d not in self.cache:
            v = self.decls[d]
            self.cache[d] = self.resolver.resolve(v.get("body", ""), v["ns"], v["opens"], loose=False) - {d}
        return self.cache[d]

    def of(self, roots):
        seen, queue = set(), [d for d in roots if d in self.decls and d not in NOISE]
        while queue:
            d = queue.pop()
            if d not in seen and d not in NOISE:
                seen.add(d)
                queue += self.calls(d)
        return seen & self.probes


def mentions(t, d, links, decls):
    """Whether the statement of the named theorem `t` mentions the definition `d`: as the links resolve it, or
    as the projection `x.f` of an `x` of `d`'s class."""
    if t in links.get(d, []):
        return True
    cls, _, last = d.rpartition(".")
    stmt = decls[t]["stmt"] if t in decls else ""
    return bool(cls) and cls.split(".")[-1] in stmt and re.search(r"\." + re.escape(last) + r"\b", stmt) is not None


def named_about(d, theorems, links, decls):
    """Whether one of the theorems (by name, no instance field) mentions the definition."""
    return any(t in decls and mentions(t, d, links, decls) for t in theorems)


def stem_hit(short, d):
    """Whether the definition is named like the operation."""
    s, st = short.rstrip("_").lower(), stem(d)
    return bool(st) and (st == s or st.startswith(s) or (s.startswith(st) and len(st) >= 4))


def flags_of(op, found, entry, decls, links, reach):
    """`(open, asks)`: what keeps the script from establishing the classification `proven`. `open` are the flags
    of a `proven` classification (which an override answers by naming definitions and theorems), `asks` those
    of the handler and of the definitions it reaches, which an override must list."""
    lean = entry["lean"]
    asks = [f"dtype:{b}" for b in found["branches"]]
    asks += [f"probe:{p}" for p in sorted(reach.of(set(lean) | set(found["defs"])))]
    asks += ["refusal"] if found["refused"] else []
    if entry["status"] != "proven":
        return [], asks
    flags = []
    if not lean:
        flags.append("interface")
    elif not any(stem_hit(op.split(".", 1)[-1], d) for d in lean):
        flags.append("unmatched")
    flags += [f"no-theorem:{d}" for d in lean if not named_about(d, entry["names"], links, decls)]
    return flags + asks, asks


def unused_decisions(decisions, used):
    """The decisions about an operation no ORACLE test calls."""
    return [f"{DECISIONS}: `{section}` names `{op}`, which no test calls: remove the entry"
            for section in ("overrides", "trivial", "variants") for op in sorted(decisions.get(section, {}))
            if op not in used]


def apply_decisions(op, ops, decisions, decls, links=None, flags=(), asks=(), found=None):
    """The reviewed decisions of one operation (override, trivial list, variants) applied; returns the problems.
    An operation with `flags` is certified only by an override."""
    e, o = ops[op], decisions.get("overrides", {}).get(op)
    auto = {"status": e["status"], "lean": list(e.get("lean", [])), "names": list(e.pop("names", []))}
    problems, where = [], f"{DECISIONS}: {op}"
    # flagged: undecided, whatever the classification said
    if flags:
        e.update(status="unproven", note="undecided: " + ", ".join(flags), theorems=[])
    # an override, checked where it claims proven
    if o:
        theorems = o.get("theorems", [])
        unknown = [t for t in theorems if t not in decls]
        if unknown:
            raise SystemExit(f"certificates: {DECISIONS}: {op} names unknown theorems {unknown}")
        lean = o.get("lean", auto["lean"])
        if o["status"] in ("proven",) + EXTENDED:
            problems = override_problems(op, o, lean, decisions, decls, links, auto, flags, asks, found)
        elif o.get("flags"):
            problems.append(f"{where}: `flags` belong to a `proven` override: remove them")
        elif o["status"] == "trivial" and auto["status"] == "trivial" and op in decisions.get("trivial", {}):
            problems.append(f"{where} is no longer needed: the trivial list already has it")
        status = "unproven" if problems and o["status"] in ("proven",) + EXTENDED else o["status"]
        e.update(status=status, note=o["reason"], lean=lean)
        e["theorems"] = [describe(t, decls) for t in theorems] if "theorems" in o else e["theorems"]
    elif flags:
        # no decision for a flagged operation
        problems.append(f"{op} looks proven but the script cannot establish it ({', '.join(flags)}): read the "
                        f"definition and its theorem and record a decision in {DECISIONS} (`overrides`: "
                        "`proven` with `lean`, `theorems` and `flags`, or `unproven` with the reason)")
    elif e["status"] == "trivial":
        reason = decisions.get("trivial", {}).get(op)
        e.update(note=reason) if reason else e.update(
            status="unproven", note="no CORALean definition found for the handler's result; not reviewed as trivial")
    # what is not certified lists no theorem, and says what is missing
    if e["status"] not in CERTIFIED + EXTENDED:
        e["theorems"] = []
        e["missing"] = e.get("note", "no theorem")
    for v in decisions.get("variants", {}).get(op, []):
        ops[f"{op}:{v['literal']}"] = {"handler": e["handler"], "lean": v.get("lean", []),
                                       "theorems": [describe(t, decls) for t in v.get("theorems", [])],
                                       "status": v["status"], "note": v["reason"], "missing": v["reason"]}
    return problems


def default_problems(decisions):
    """The operations with variants whose default (the variant that a call without a method runs, or null
    if the operation is none of them) is not named, or named wrongly."""
    defaults, variants = decisions.get("defaults", {}), decisions.get("variants", {})
    out = [f"{DECISIONS}: `defaults` names `{op}`, which has no variants: remove the entry"
           for op in sorted(set(defaults) - set(variants))]
    for op, listed in sorted(variants.items()):
        if op not in defaults:
            out.append(f"{DECISIONS}: {op} has variants and no `defaults` entry: name the variant that a call "
                       "without a method runs, or null if it runs none of them")
        elif defaults[op] is not None and defaults[op] not in [v["literal"] for v in listed]:
            out.append(f"{DECISIONS}: the default `{defaults[op]}` of {op} is none of its variants")
    return out


def variants_of(op, decisions, text):
    """What a test with the source `text` runs of `op`: the variants whose literal it sends; `op` itself if it
    sends none, and with it the default variant, which also counts if the test calls the operation without a
    method next to a literal (a test that cannot be read this way counts as running the default)."""
    listed = [v["literal"] for v in decisions.get("variants", {}).get(op, [])]
    hit = [f"{op}:{literal}" for literal in listed if f'"{literal}"' in text]
    default = decisions.get("defaults", {}).get(op)
    if default not in listed:
        return hit or [op]
    variant = f"{op}:{default}"
    if hit and (variant in hit or not default_call(op, text)):
        return hit
    return hit + [op, variant]


def default_call(op, text):
    """Whether `text` calls the method of `op` (`x.name(...)`, `name_impl(...)`) without a string literal."""
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", op.split(".", 1)[-1].rstrip("_")).lower()
    for m in re.finditer(rf"(?:\b\w+\.{name}|\b{name}_impl)\(", text):
        depth, end = 1, m.end()
        while end < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        if '"' not in text[m.end():end]:
            return True
    return False


def doubled_keys(repo):
    """The decisions that stand twice, as a merge leaves them: JSON keeps the last one without a word."""
    doubled = []

    def once(pairs):
        names = [k for k, _ in pairs]
        doubled.extend(k for k in dict.fromkeys(names) if names.count(k) > 1)
        return dict(pairs)

    path = repo / cov.FOLDER / DECISIONS
    if path.is_file():
        json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=once)
    return [f"{DECISIONS}: `{k}` stands twice: keep one of the entries" for k in doubled]


def override_problems(op, o, lean, decisions, decls, links, auto, flags, asks, found):
    """What is wrong with a `proven` override, or one of an extended certificate (the same duties: named
    theorems about the definitions and the answered flags; a `reals` one may serve nearest only)."""
    out, where = [], f"{DECISIONS}: {op}"
    theorems = o.get("theorems", [])
    # named theorems about each definition; a query has nothing to prove
    if o["status"] == "query":
        pass
    elif not theorems:
        out.append(f"{where} is proven without a named theorem: list it in `theorems`")
    else:
        # the construction has nothing to prove: one theorem about what is evaluated on the object is enough
        bare = [d for d in lean if not named_about(d, theorems, links, decls)]
        if o["status"] == "constructor" and len(bare) < len(lean):
            bare = []
        if bare or not lean:
            out.append(f"{where}: no listed theorem mentions {bare or 'any definition'}: name the definition the "
                       "handler runs in `lean` and a theorem about it")
    # the flags it checked, the refusal at every guaranteed dtype, and whether it is needed at all
    missing, stale = sorted(set(asks) - set(o.get("flags", []))), sorted(set(o.get("flags", [])) - set(asks))
    if missing:
        out.append(f"{where} is proven but does not answer {missing}: check them and list them in `flags`, or "
                   "decide unproven")
    if stale:
        out.append(f"{where} answers {stale}, which the script does not raise: remove them")
    if found and found["unguaranteed"] and o["status"] == "proven":
        out.append(f"{where} is proven, but the handler serves it at nearest only (requireUnguaranteed): that "
                   "contradicts the script; decide conditional or unproven")
    if o["status"] == "proven" and auto["status"] == "proven" and not flags and set(theorems) <= set(auto["names"]) \
            and set(lean) <= set(auto["lean"]):
        out.append(f"{where} is no longer needed: the script establishes it without the override")
    return out


# ------------------------------------------------------------------------- CORA.cpp's tests

LITERAL = re.compile(r'"([a-zA-Z]+\.[A-Za-z0-9_]+)"')


def operation_names(repo, handlers):
    """Every candidate name: the literals of the client and the oracle tests, and the oracle's name lists."""
    out = set()
    for f in sorted((repo / "src/global/oracle").glob("*.cpp")) + sorted((repo / "tests/global/oracle").glob("*")):
        if f.is_file():
            text = f.read_text(encoding="utf-8", errors="replace")
            out |= set(LITERAL.findall(text)) | set(re.findall(r'ask\("([a-zA-Z]+)"', text))
    # the names the oracle serves: `xOpNames.map ("cls." ++ ·)`
    lists = {}
    for name, bodies in handlers.bodies.items():
        for _, body in bodies:
            if re.search(r"Names\w*$", name) and "List String" in body:
                lists[name] = body
    for _, body in handlers.bodies.get("classOpNames", []) + handlers.bodies.get("opNames", []):
        for m in re.finditer(r"\(?(\w+Names\w*)\s*(?:\+\+\s*(\w+))?\)?\.map\s*\(\"(\w+)\.\"", body):
            out |= {f"{m.group(3)}.{x}" for n in (m.group(1), m.group(2)) if n for x in names_of(n, lists)}
    return sorted(out)


def names_of(name, lists, seen=()):
    """The strings of an oracle name list, the lists it appends included."""
    body = lists.get(name, "")
    out = set(re.findall(r'"(\w+)"', body.split(":=", 1)[-1]))
    for ref in re.findall(r"\b(\w+Names\w*)\b", body.split(":=", 1)[-1]):
        if ref != name and ref not in seen:
            out |= names_of(ref, lists, seen + (name,))
    return out


def client_functions(repo, known):
    """`{file stem: {Class::method or function: {operation}}}` of the C++ client, helpers followed."""
    out = {}
    for f in sorted((repo / "src/global/oracle").glob("*.cpp")):
        lines = f.read_text(encoding="utf-8").split("\n")
        funcs, calls, i = defaultdict(set), defaultdict(set), 0
        while i < len(lines):
            m = re.match(r"^(?!\s)(?!//)(?!#)(?!namespace)(?!using)(?!}).*?(?:(\w+)::)?(~?\w+)\s*\(", lines[i])
            if not m or lines[i].rstrip().endswith(";"):
                i += 1
                continue
            name, j = (m.group(1) + "::" if m.group(1) else "") + m.group(2), i
            # the body ends where its braces close at the end of a line, a one-line function at its own
            depth, seen = 0, False
            while j < len(lines):
                code = NOCODE.sub(" ", lines[j]).rstrip()
                depth, seen = depth + code.count("{") - code.count("}"), seen or "{" in code
                if seen and depth <= 0 and code.endswith("}"):
                    break
                j += 1
            body = "\n".join(lines[i:j + 1])
            funcs[name] |= {x for x in LITERAL.findall(body) if x in known}
            calls[name] |= set(re.findall(r"\b(\w+)\s*\(", body[len(lines[i]):]))
            i = j + 1
        # the helpers a function calls, three levels deep
        for _ in range(3):
            for n in sorted(funcs):
                for c in calls[n]:
                    for n2 in sorted(funcs):
                        if n2.split("::")[-1] == c and n2 != n:
                            funcs[n] |= funcs[n2]
        out[f.stem] = funcs
    return out


# comments and literals, which hold no call; then the tokens of the rest
NOCODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])+\'|^[ \t]*#[^\n]*', re.S | re.M)
WORD = re.compile(r"[A-Za-z_]\w*|::|->|\d[\w.']*|\S")
OPEN, CLOSE = {"(": ")", "[": "]", "{": "}", "<": ">"}, {")": "(", "]": "[", "}": "{"}
# the methods of a client object whose result is CORA.cpp's
TO_CORA = ("gather", "nominal")


class Source:
    """The tokens of a test and the names that are objects of the client (`lean::`) in each scope."""

    def __init__(self, text):
        self.t = WORD.findall(NOCODE.sub(" ", text))
        self.calls = set()

    def word(self, i):
        return self.t[i] if 0 <= i < len(self.t) else ""

    def ident(self, i):
        return bool(re.match(r"[A-Za-z_]", self.word(i)))

    def pair(self, i, step):
        """The index of the bracket that closes (step 1) or opens (step -1) the one at `i`."""
        end = self.word(i)
        other = OPEN[end] if step > 0 else CLOSE[end]
        depth = 0
        while 0 <= i < len(self.t):
            depth += {end: 1, other: -1}.get(self.t[i], 0)
            if depth == 0:
                return i
            i += step
        return i

    def lean_at(self, i):
        """The class of `lean::<Class>` or `cora::lean::<Class>` that starts at `i`, else None."""
        i += 2 if self.word(i) == "cora" and self.word(i + 1) == "::" else 0
        if self.word(i) == "lean" and self.word(i + 1) == "::" and self.ident(i + 2):
            return self.word(i + 2)
        return None

    def root(self, dot):
        """`(start, lost)` of the postfix expression that ends before the `.` at `dot`; `lost` if a method on
        the way hands out CORA.cpp's object."""
        i, lost = dot - 1, False
        while i >= 0:
            if self.t[i] in (")", "]", "}"):
                i = self.pair(i, -1)
                if self.ident(i - 1) and self.word(i - 1) != "return":
                    i -= 1
                    continue
                break
            if self.ident(i):
                lost = lost or (self.t[i] in TO_CORA and self.word(i - 1) == ".")
                if self.word(i - 1) in (".", "->", "::"):
                    i -= 2
                    continue
            break
        return max(i, 0), lost

    def value(self, i, scopes):
        """`(is a client object, its class or "")` of the expression that starts at `i`."""
        while self.word(i) in ("(", "&", "*", "std", "::", "move"):
            i += 1
        cls = self.lean_at(i)
        if cls is not None:
            return True, cls
        for scope in reversed(scopes):
            if self.word(i) in scope:
                return scope[self.word(i)]
        return False, ""

    def declare(self, i, scopes):
        """Records what the declaration at `i` names, if `i` starts one."""
        cls = self.lean_at(i)
        if cls is not None:
            j = i + (5 if self.word(i) == "cora" else 3)
            # the closing brackets of a container, references and pointers
            while self.word(j) in ("&", "*", ">", "const"):
                j += 1
            if self.ident(j):
                scopes[-1][self.word(j)] = (True, cls)
                # a constructor of the client's object
                if self.word(j + 1) in ("(", "{"):
                    self.calls.add((cls, cls))
        elif self.word(i) == "auto":
            j = i + 1
            while self.word(j) in ("&", "*"):
                j += 1
            names, j = ([w for w in self.t[j + 1:self.pair(j, 1)] if w != ","], self.pair(j, 1) + 1) \
                if self.word(j) == "[" else ([self.word(j)], j + 1)
            if self.word(j) in ("=", ":", "{"):
                found = self.value(j + 1, scopes)
                scopes[-1].update({n: found for n in names})
        elif self.ident(i) and self.ident(i + 1) and self.word(i + 2) in ("=", ";", "(", "{", ":", ",", ")") \
                and re.match(r"[A-Z]|int|bool|double|auto", self.word(i)) and self.word(i - 1) != "::":
            scopes[-1][self.word(i + 1)] = (False, "")

    def call(self, i, scopes):
        """Records the call of the method or function at `i`, if it is one of the client's."""
        name, before = self.word(i), self.word(i - 1)
        if before in (".", "->"):
            start, lost = self.root(i - 1)
            is_lean, cls = self.value(start, scopes)
            if is_lean and not lost:
                # the class is known if the method is called on the object itself
                direct = i - start == 2 or (self.lean_at(start) is not None and self.word(i - 2) in (")", "}"))
                self.calls.add((cls if direct else "", name))
                return
        elif before == "::":
            start = i - 1
            while self.word(start) == "::" and self.ident(start - 1):
                start -= 2
            cls = self.lean_at(start + 1)
            if cls is not None:
                self.calls.add((cls if cls != name else None, name))
                return
        # a method that takes a client object is the client's, however its receiver is typed
        if before in (".", "->"):
            j, end = i + 2, self.pair(i + 1, 1)
            if j < end and self.value(j, scopes)[0]:
                self.calls.add(("", name))

    def scan(self):
        """`{(class, method)}` of the client calls; the class is "" if unknown, None for a free function."""
        scopes = [{}]
        for i, w in enumerate(self.t):
            if w == "{":
                scopes.append({})
            elif w == "}" and len(scopes) > 1:
                scopes.pop()
            elif self.ident(i):
                self.declare(i, scopes)
                if self.word(i + 1) == "(":
                    self.call(i, scopes)
        return self.calls


def lean_calls(text):
    """`{(class, method)}` that the test `text` calls on the client (see Source.scan)."""
    return Source(text).scan()


def client_called(calls, cls, meth, named):
    """Whether `calls` holds the client's `cls::meth` (a free function if `cls` is empty)."""
    if not cls:
        return (None, meth) in calls
    return (cls, meth) in calls or (("", meth) in calls and cls in named)


def tests_of(repo, known):
    """`{test: {tags, ops, text}}` of the ORACLE tests: the operations they name (`oracle::run` labels and
    requests, a label `"cls." + name` by the rows it tags), else the client calls they make."""
    client, out = client_functions(repo, known), {}
    for f in sorted((repo / "tests/global/oracle").glob("test_*.cpp")):
        text = f.read_text(encoding="utf-8")
        tags = re.findall(r"^// ORACLE: (\S+)", text, re.M)
        if not tags:
            continue
        includes = re.findall(r'#include "cora/global/oracle/(\w+)\.h"', text)
        for header in re.findall(r'#include "(\w+_oracle_testing\.h)"', text):
            more = (f.parent / header).read_text(encoding="utf-8")
            includes += re.findall(r'#include "cora/global/oracle/(\w+)\.h"', more)
            text += more
        ops = {x for x in LITERAL.findall(text) if x in known}
        for cls in re.findall(r'oracle::run\(\s*"(\w+)\."\s*\+', text):
            ops |= {f"{cls}.{re.sub(r'.m$', '', t.split(':')[-1] if ':' in t else t.split('/')[-1])}"
                    for t in tags} & known
        # the client calls of the test: a method called on an object of the client (`lean::`)
        calls = lean_calls(text)
        named_classes = set(re.findall(r"\blean::(\w+)\b", text))
        via = {op for stem_ in includes for n, s in client.get(stem_, {}).items()
               for cls, _, meth in [n.rpartition("::")]
               if meth not in ("ask", "main", "run", "check") and client_called(calls, cls, meth, named_classes)
               for op in s}
        labels = re.findall(r'oracle::run\(\s*"([^"]+)"', text)
        named = ops if labels and all(label in known for label in labels) else ops | via
        out[f.relative_to(repo).as_posix()] = {"tags": tags, "ops": sorted(named), "text": text}
    return out


def row_keys(repo):
    """`{test: [row]}`: the rows the ORACLE tags of each test name."""
    inventory = cov.load_json(repo / cov.FOLDER / "cora-inventory.json")
    ledger, _, _ = cov.algorithms_of(repo)
    out = defaultdict(set)
    for f in sorted((repo / "tests/global/oracle").glob("test_*.cpp")):
        for tag in re.findall(r"^// ORACLE: (\S+)", f.read_text(encoding="utf-8"), re.M):
            key, error = cov.resolve(tag, inventory.get("groups", {}), ledger)
            if key and not error:
                out[f.relative_to(repo).as_posix()].add(key)
    return {k: sorted(v) for k, v in out.items()}


def row_ops(key, names):
    """The operations of a test that a row's method names (all of them if none does): by the names as they
    are, else without a prefix `get`, `calc`, `nn` and a suffix `Layer` (`nnGroupSortLayer` is `groupSort`)."""
    def bare(name):
        return re.sub(r"^(get|calc|nn)(?=[a-z]{4})", "", name).removesuffix("layer")

    def matches(meth, short):
        return short == meth or (len(short) >= 4 and meth.startswith(short)) or \
            (len(meth) >= 4 and short.startswith(meth))

    meth = re.sub(r"^priv_", "", key.split("/")[-1]).lower().rstrip("_")
    shorts = {o: o.split(".", 1)[-1].split(":")[0].lower().rstrip("_") for o in names}
    hit = [o for o in names if matches(meth, shorts[o])]
    hit = hit or [o for o in names if matches(bare(meth), bare(shorts[o]))]
    return hit or names


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
