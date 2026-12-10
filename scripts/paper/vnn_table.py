"""vnn_table - the paper's tables of the final VNN-COMP 2026 results: solved instances and scores per tool

One row per benchmark, grouped by the size n of its largest input, and per tool the verified,
falsified and unknown instances, bold where (tied) best, then the sums and the official score of each
track; the summary sums each track and each group, the score above the counts. The table has a column
per CORA++ machine (A100, laptop), the summary only the A100's, as CORA++.

Syntax:
          python scripts/paper/vnn_table.py [--check]

Reads:
          examples/vnncomp/results/final_results.csv (per benchmark and tool the official counts and
          score) and examples/vnncomp/results/input_dims.csv (each benchmark's input dimensions, the n
          of the paper)

Writes:
          docs/paper/generated/vnn-comp-table.tex and vnn-comp-summary.tex

Checks:
          --check renders the tables and compares them with the committed files, writes nothing

Updates:
          --input-dims DIR writes input_dims.csv from the vnnlib files of DIR/<benchmark>/1.0/ (else 2.0/)

Exit code:
          0 if the files are written or up to date, else 1 with what is wrong.
"""

# Authors:       Claude Opus 5.5
# Written:       24-November-2026
# Last update:   30-November-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import csv
import gzip
import math
import re
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed files, write nothing")
    parser.add_argument("--input-dims", metavar="DIR", help="write input_dims.csv from the benchmarks in DIR")
    args = parser.parse_args()
    if args.input_dims:
        return write_input_dims(Path(args.input_dims))
    table, scores, problems = load(REPO / RESULTS)
    dims = load_dims(REPO / DIMS)
    problems += [f"vnn_table: {DIMS} has no row of {b}" for b in table if b not in dims]
    if problems:
        print("\n".join(problems))
        return 1
    texts = {OUTPUT: render(table, dims, scores), SUMMARY: render_summary(table, dims, scores)}
    # the totals in the log, so that a reader sees the state without the PDF
    for tool, _ in TOOLS:
        solved = sum(table[b][tool]["verified"] + table[b][tool]["falsified"] for b in table if tool in table[b])
        print(f"{tool}: {solved} solved")
    # compare with the committed files, or write them
    stale = [name for name, text in texts.items()
             if not (REPO / name).exists() or (REPO / name).read_text(encoding="utf-8") != text]
    if args.check:
        for name in stale:
            print(f"  {name} is stale; run python3 scripts/paper/vnn_table.py")
        return 1 if stale else 0
    for name, text in texts.items():
        (REPO / name).parent.mkdir(parents=True, exist_ok=True)
        (REPO / name).write_text(text, encoding="utf-8")
        print(f"vnn_table: wrote {name}")
    return 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

REPO = Path(__file__).resolve().parents[2]
# the input and the two outputs
RESULTS = "examples/vnncomp/results/final_results.csv"
DIMS = "examples/vnncomp/results/input_dims.csv"
OUTPUT = "docs/paper/generated/vnn-comp-table.tex"
SUMMARY = "docs/paper/generated/vnn-comp-summary.tex"
# a tabular wider than the line shrinks to it (graphicx), a narrower one keeps its size
FIT = r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%"
# the summary's rows: a benchmark by its largest input n, below each bound (the last without one)
SIZES = ((r"Small ($n < 100$)", 100), (r"Medium ($100 \le n < 1\,000$)", 1000), (r"Large ($n \ge 1\,000$)", None))
# the benchmarks of VNN-COMP 2026's extended track; the others are its regular track (the ranking)
EXTENDED = {"adaptive_cruise_control_non_linear_2026", "cctsdb_yolo_2023", "collins_aerospace_benchmark",
            "isomorphic_acasxu_2026", "monotonic_acasxu_2026", "smart_turn_multimodal_2026"}
TRACKS = (("Regular track", False), ("Extended track", True))
# the columns (the CSV's name, the header): the top VNN-COMP tools by name, then CORA++ per machine
OTHERS = (("alpha-beta-CROWN", r"$\alpha,\!\beta$-CROWN"), ("CORA", "CORA"), ("PyRAT", "PyRAT"),
          ("vibecheck", "vibecheck"))
TOOLS = (*OTHERS, ("CORA++ A100", "CORA++"), ("CORA++ laptop", "CORA++"))
# the summary of the main body: the A100 alone, as CORA++
SUMMARY_TOOLS = (*OTHERS, ("CORA++ A100", "CORA++"))
# the machines' columns of the table, under one CORA++ heading
SUB = {"CORA++ A100": "Server", "CORA++ laptop": "Laptop"}
# the short names of the long benchmark names, so that the table fits the line width
SHORT = {"challenging_certified_training_2026": "cert_training", "traffic_signs_recognition_2023": "traffic_signs",
         "adaptive_cruise_control_non_linear_2026": "acc_non_linear", "collins_aerospace_benchmark": "collins_aero",
         "smart_turn_multimodal_2026": "smart_turn"}
# the mark of a benchmark of the extended track (the others are the regular track)
EXT_MARK = r"\mathrm{e}"


def load(path):
    """Per benchmark its instances and per tool its counts (a tool that did not enter it: absent), the
    official scores `{(benchmark, tool): percent}`, and what is wrong with the rows."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = {t for t, _ in TOOLS}
    problems = [f"vnn_table: {path.name}: unknown tool {r['tool']!r}" for r in rows if r["tool"] not in names]
    problems += [f"vnn_table: {path.name}: {r['benchmark']} {r['tool']}: the counts do not sum to the instances"
                 for r in rows if int(r["verified"]) + int(r["falsified"]) + int(r["unknown"]) != int(r["instances"])]
    table, scores = {}, {}
    for r in sorted(rows, key=lambda r: r["benchmark"].lower()):
        entry = table.setdefault(r["benchmark"], {"instances": int(r["instances"])})
        entry[r["tool"]] = {k: int(r[k]) for k in ("verified", "falsified", "unknown")}
        scores[(r["benchmark"], r["tool"])] = float(r["score"])
    return table, scores, problems


def load_dims(path):
    """`{benchmark: (fewest, most)}` input dimensions of the committed CSV; empty if it is absent."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["benchmark"]: (int(r["min"]), int(r["max"])) for r in csv.DictReader(f)}


def write_input_dims(root):
    """Writes input_dims.csv: per benchmark the fewest and most inputs of a property of version 1.0
    (of 2.0 for a benchmark that has no 1.0 instances)."""
    out = []
    for bench in sorted(p for p in root.iterdir() if p.is_dir()):
        versions = [bench / v / "instances.csv" for v in ("1.0", "2.0")]
        inst = next((v for v in versions if v.exists() and v.stat().st_size), None)
        if inst is None:
            continue
        with inst.open(newline="", encoding="utf-8") as f:
            names = {row[1].strip() for row in csv.reader(f) if len(row) > 1}
        found = [n for n in (count_inputs(inst.parent / name) for name in sorted(names)) if n]
        if found:
            out.append((inst.parent.parent.name, min(found), max(found)))
    # one row per benchmark, sorted, so that a rerun on the same benchmarks changes nothing
    with (REPO / DIMS).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["benchmark", "min", "max"])
        writer.writerows(out)
    print(f"vnn_table: wrote {DIMS} ({len(out)} benchmarks)")
    return 0


def count_inputs(path):
    """The inputs that a vnnlib property declares (plain or gzipped), or None without the file: the X_i
    of version 1.0, or the entries of the first network's `declare-input` tensors of version 2.0."""
    for p in (path, path.with_name(path.name + ".gz")):
        if p.exists():
            opener = gzip.open if p.suffix == ".gz" else open
            seen, entries, networks = set(), 0, 0
            with opener(p, "rt", encoding="utf-8") as f:
                for line in f:
                    m = re.match(r"\s*\(declare-const X_(\d+)", line)
                    shape = re.match(r"\s*\(declare-input \S+ \S+ \[([\d,\s]+)\]", line)
                    networks += line.lstrip().startswith("(declare-network")
                    if m:
                        seen.add(int(m.group(1)))
                    elif shape and networks <= 1:
                        entries += math.prod(int(d) for d in shape.group(1).split(","))
                    elif (seen or entries) and line.lstrip().startswith("(assert"):
                        break
            return len(seen) or entries
    return None


def fmt_dims(span):
    """The input dimension, or the range of a benchmark whose networks differ; thin spaces in thousands."""
    def num(n):
        return f"{n:,}".replace(",", r"\,")
    lo, hi = span
    return num(lo) if lo == hi else f"{num(lo)}--{num(hi)}"


def natural(text):
    """The key of a natural, case-insensitive sort: digit runs by value, those with a leading zero as
    decimals (HEAT01 < HEAT02, W001 < W005 < W01, middle-19.5 < middle-22.5)."""
    return [(1, float("0." + part) if part[0] == "0" and len(part) > 1 else int(part)) if part.isdigit()
            else (0, part) for part in re.split(r"(\d+)", text.lower()) if part]


def label(benchmark):
    """The benchmark's short name or its name without the year, underscores escaped, marked if extended."""
    name = SHORT.get(benchmark, re.sub(r"_?20\d\d$", "", benchmark)).replace("_", r"\_")
    return name + (rf"$^{EXT_MARK}$" if benchmark in EXTENDED else "")


def header(first, tools, lead):
    """The header row: the bold tool names; the machines' columns under one CORA++ heading, the other
    names on the row of the machines."""
    names = [rf"\textbf{{{h}}}" for t, h in tools if t not in SUB or len(tools) == len(SUMMARY_TOOLS)]
    machines = [SUB[t] for t, _ in tools if t in SUB] if len(tools) != len(SUMMARY_TOOLS) else []
    if not machines:
        return rf"\textbf{{{first}}} & " + " & ".join(names) + r" \\"
    start = len(names) + lead + 1
    return (" & " * (len(names) + lead) + rf"\multicolumn{{{len(machines)}}}{{c@{{}}}}{{\textbf{{CORA++}}}} \\"
            + "\n" + rf"\cmidrule(l){{{start}-{start + len(machines) - 1}}}" + "\n"
            + rf"\textbf{{{first}}} & " + " & ".join(names) + " & "
            + " & ".join(rf"\textbf{{{m}}}" for m in machines) + r" \\")


def render(table, dims, scores):
    """The appendix's table: a tabular in booktabs style (the paper's float holds it whole, on one page),
    verified/falsified/unknown per tool and machine, the official score of each track below."""
    ncols = len(TOOLS) + 2
    # the header has the input dimension after the benchmark
    head = header("Benchmark", TOOLS, 2).replace(r"\textbf{Benchmark} & ", r"\textbf{Benchmark} & \textbf{$n$} & ")
    # the tabular whole; the float, its caption and label are the paper's
    out = [f"% Generated by scripts/paper/vnn_table.py from {RESULTS}; do not edit.",
           "% Needs booktabs; the float, its caption and label are the paper's own.",
           r"\tiny", r"\setlength{\tabcolsep}{1.25pt}",
           FIT, r"\begin{tabular}{@{}lr" + "c" * len(TOOLS) + "@{}}",
           r"\toprule", head, r"\midrule"]
    # per size heading, the benchmarks sorted by natural(label); `--`: a tool did not enter one
    order = [(name, b) for name, _ in SIZES
             for b in sorted(table, key=lambda b: natural(label(b))) if size_of(dims[b][1]) == name]
    for i, (group, b) in enumerate(order):
        if i == 0 or order[i - 1][0] != group:
            out += ([r"\midrule"] if i else []) + [rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{\textit{{{group}}}}} \\"]
        shown = [table[b][t] for t, _ in TOOLS if t in table[b]]
        bests = (max(e["verified"] for e in shown), max(e["falsified"] for e in shown),
                 min(e["unknown"] for e in shown))
        cells = [triple((e["verified"], e["falsified"], e["unknown"]), bests) if (e := table[b].get(t)) else "--"
                 for t, _ in TOOLS]
        out.append(" & ".join([label(b), fmt_dims(dims[b]), *cells]) + r" \\")
    # the total over every benchmark; a benchmark a tool did not enter counts as unsolved (VNN-COMP's rule)
    total, cells = sum_cells(table, list(table), TOOLS)
    out += [r"\midrule", " & ".join([rf"\multicolumn{{2}}{{@{{}}l}}{{All ({total} instances)}}", *cells]) + r" \\"]
    # the official score of each track, as in the summary
    out.append(r"\midrule")
    for name, ext in TRACKS:
        benches = [b for b in table if (b in EXTENDED) == ext]
        out.append(" & ".join([rf"\multicolumn{{2}}{{@{{}}l}}{{{name} (score)}}",
                               *score_cells(scores, benches, TOOLS)]) + r" \\")
    # the mark of the extended track, below the rule
    out += [r"\bottomrule \\",
            rf"\multicolumn{{{ncols}}}{{@{{}}p{{\linewidth}}@{{}}}}{{$^{EXT_MARK}$~Extended track; all other "
            r"benchmarks form the regular track.} \\", r"\end{tabular}}"]
    return "\n".join(out) + "\n"


def render_summary(table, dims, scores):
    """The main body's summary: per track of VNN-COMP and per size of the input, per tool the summed
    official score, bold where (tied) best, and below it verified/falsified/unknown (a benchmark a tool
    did not enter counts as unsolved)."""
    groups = [(name, [b for b in table if (b in EXTENDED) == ext]) for name, ext in TRACKS]
    groups += [(name, [b for b in table if size_of(dims[b][1]) == name]) for name, _ in SIZES]
    # the tabular whole, a row per track and per size; the float is the paper's
    out = [f"% Generated by scripts/paper/vnn_table.py from {RESULTS}; do not edit.",
           "% Needs booktabs; the float, its caption and label are the paper's own.",
           r"\small", r"\setlength{\tabcolsep}{4pt}",
           FIT, r"\begin{tabular}{@{}l" + "c" * len(SUMMARY_TOOLS) + "@{}}",
           r"\toprule", header("", SUMMARY_TOOLS, 1), r"\midrule"]
    for i, (name, benches) in enumerate(groups):
        if not benches:
            continue
        if i == len(TRACKS):
            out.append(r"\midrule")
        # the group's score, its counts below
        _, cells = sum_cells(table, benches, SUMMARY_TOOLS)
        out.append(" & ".join([name, *score_cells(scores, benches, SUMMARY_TOOLS)]) + r" \\")
        out.append(" & ".join(["", *(rf"{{\tiny ({c})}}" for c in cells)]) + r" \\[2pt]")
    out += [r"\bottomrule", r"\end{tabular}}"]
    return "\n".join(out) + "\n"


def score_cells(scores, benches, tools):
    """Per tool the summed official score of the benchmarks (one decimal, bold where best); a benchmark
    the tool did not enter scores 0."""
    sums = [sum(scores.get((b, t), 0.0) for b in benches) for t, _ in tools]
    best = max(sums)
    return [rf"\textbf{{{x:.1f}}}" if round(x, 1) == round(best, 1) else f"{x:.1f}" for x in sums]


def sum_cells(table, benches, tools):
    """The instances of the benchmarks and per tool its summed cell; a benchmark the tool did not enter
    counts as unsolved (VNN-COMP's rule)."""
    instances = sum(table[b]["instances"] for b in benches)
    sums = []
    for t, _ in tools:
        v = sum(table[b][t]["verified"] for b in benches if t in table[b])
        f = sum(table[b][t]["falsified"] for b in benches if t in table[b])
        sums.append((v, f, instances - v - f))
    bests = (max(x[0] for x in sums), max(x[1] for x in sums), min(x[2] for x in sums))
    return instances, [triple(x, bests) for x in sums]


def size_of(n):
    """The summary row of a benchmark whose largest input has n entries."""
    return next(name for name, bound in SIZES if bound is None or n < bound)


def triple(vfu, bests):
    """verified/falsified/unknown, each number bold where it is (tied) best of its row: the most verified,
    the most falsified, the fewest unknown; the slashes bold too when all three are."""
    bold = [x == b for x, b in zip(vfu, bests, strict=True)]
    if all(bold):
        return rf"\textbf{{{vfu[0]}/{vfu[1]}/{vfu[2]}}}"
    return "/".join(rf"\textbf{{{x}}}" if on else str(x) for x, on in zip(vfu, bold, strict=True))


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
