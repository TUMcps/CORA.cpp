"""arch_table - the paper's long table of the ARCH-COMP26 times: every tool of the reports and CORA.cpp

One row per ARCH-COMP26 instance that CORA.cpp runs, by category, with its system dimension n;
a column per tool with a report time, then CORA.cpp (CORA++ in the paper) and the speedup = (the
fastest counted time of another tool) / (CORA.cpp's time). A time counts as the README's best-tool
column does: the expected verdict, on the report's problem. The fastest counted time is bold.

Syntax:
          python scripts/paper/arch_table.py [--check]

Reads:
          examples/benchmarks/README.md (CORA.cpp's verdicts and times, the main tables of the
          sections AFF, NLN and AINNCS results; never copied by hand) and
          examples/data/benchmarks/arch26_tool_times.csv (the other tools' times, with the report
          table of each and why a time does not count) and arch26_dimensions.csv (the n)

Writes:
          docs/paper/generated/arch-comp-table.tex (sync_paper.py copies it into the paper)

Checks:
          --check renders the table and compares it with the committed file, writes nothing

Exit code:
          0 if the file is written or up to date, else 1 with what is wrong.
"""

# Authors:       Claude Opus 5.5
# Written:       24-November-2026
# Last update:   10-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import csv
import math
import re
import statistics
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed file, write nothing")
    args = parser.parse_args()
    readme = parse_readme((REPO / README).read_text(encoding="utf-8"))
    times = load_times(REPO / TIMES)
    dims = load_dims(REPO / DIMS)
    problems = consistency(readme, times)
    problems += [f"arch_table: {DIMS} has no row of {label}" for _, label, _ in ROWS if label not in dims]
    if problems:
        print("\n".join(problems))
        return 1
    rows = [table_row(category, label, readme[category][name], times.get(label, {}))
            for category, label, name in ROWS]
    # alphabetical within each category (a natural sort), the categories in their order
    order = [category for category, _, _ in ROWS]
    rows.sort(key=lambda r: (order.index(r["category"]), natural(r["label"])))
    texts = {OUTPUT: render(rows, dims), SUMMARY: render_summary(rows)}
    # the medians, next to the README's summary, so that a reader of the log sees both
    for category in CATEGORIES:
        values = [r["speedup"] for r in rows if r["category"] == category and r["speedup"]]
        print(f"{category}: median speedup {fmt_speedup(statistics.median(values))} over {len(values)} "
              f"instances (README summary: {readme['summary'].get(category, '?')})")
    # compare with the committed files, or write them
    stale = [name for name, text in texts.items()
             if not (REPO / name).exists() or (REPO / name).read_text(encoding="utf-8") != text]
    if args.check:
        for name in stale:
            print(f"  {name} is stale; run python3 scripts/paper/arch_table.py")
        return 1 if stale else 0
    for name, text in texts.items():
        (REPO / name).parent.mkdir(parents=True, exist_ok=True)
        (REPO / name).write_text(text, encoding="utf-8")
        print(f"arch_table: wrote {name}")
    return 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

REPO = Path(__file__).resolve().parents[2]

README = "examples/benchmarks/README.md"

TIMES = "examples/data/benchmarks/arch26_tool_times.csv"

DIMS = "examples/data/benchmarks/arch26_dimensions.csv"

OUTPUT = "docs/paper/generated/arch-comp-table.tex"

SUMMARY = "docs/paper/generated/arch-comp-summary.tex"

CATEGORIES = ("AFF", "NLN", "AINNCS")

TITLES = {"AFF": "Linear continuous and hybrid dynamics (AFF)",
          "NLN": "Nonlinear continuous and hybrid dynamics (NLN)",
          "AINNCS": "Neural-network control systems (AINNCS)"}

# every tool of the CSV: its name there and a short header
ALL_TOOLS = (("CORA", "CORA"), ("JuliaReach", "JR"), ("JuliaReach discrete-time", r"JR\textsubscript{d}"),
         ("Ariadne", "Ari"), ("DynIbex", "DI"), ("KeYmaera X", "KX"), ("PRoTECT", "PR"),
         ("CROWN-Reach", "CR"), ("immrax", "imx"))

# the tool columns of the table (the user's choice, 2026-11-24): the bold time and the speedup count these only
TOOLS = tuple(sorted((("CORA", "CORA"), ("CROWN-Reach", "CROWN-Reach"), ("JuliaReach", "JuliaReach")),
                     key=lambda tool: tool[0].lower()))  # by name; CORA++ is always last

# the one mark (CSV notes other-problem, code-differs; the README keeps the reasons), worded once
MARK = r"\dag"
NOT_COUNTED = "Not counted: solves a different problem than the benchmark states."

# the CSV notes that get the mark; a wrong or UNKNOWN verdict solves nothing: its entry is `--'
MARKED = ("other-problem", "code-differs")
UNSOLVED = "verdict"

# the rows: category, label in the table (and in the CSV), the row of the README table
ROWS = ([("AFF", name.replace("_", "-"), name) for name in (
    "HEAT01", "HEAT02", "HEAT03", "HEAT04", "CBC01", "CBC02", "CBC03", "CBF01", "CBF02", "CBF03", "RND01", "RND02",
    "RND03", "RND04", "RND05", "RND06", "SRNA01", "SRA01", "SRA02", "SRA03", "SRA04", "SRA05", "SRA06", "SRA07",
    "SRA08", "SRU01", "SRU02", "DTN01", "DTN02", "DTN03", "DTN04", "DTN05", "DTN06", "PLAA01_BND42", "PLAA01_BND50",
    "PLAD01_BND30", "PLAD01_BND42", "PLAN01", "GRBX01", "GRBX02", "BRKDC01")]
    # the brakes by the sampled analysis that ARCH26's CORA ran (its _specialized scripts)
    + [("AFF", name, f"{name}-sampled") for name in ("BRKNC01", "BRKNP01")]
    # NLN: the README's names
    + [("NLN", name, name) for name in (
        "TRAF22", "SPRE22", "ROBE25 (1)", "ROBE25 (2)", "ROBE25 (3)", "CVDP23",
        "LALO20 W001", "LALO20 W005", "LALO20 W01", "TSPS25", "LOVO25")]
    # AINNCS: the report's instances; where the README has two rows, the one of the report's problem
    + [("AINNCS", label, name) for label, name in (
        ("Unicycle", "Unicycle reach, with the report's disturbance w"),
        ("ACC", "ACC safe-distance"),
        ("TORA remain", "TORA remain"),
        ("TORA reach-tanh", "TORA reach-tanh"),
        ("TORA reach-sigmoid", "TORA reach-sigmoid"),
        ("Single Pendulum", "Single Pendulum reach"),
        ("DP less-robust", "Double Pendulum less-robust"),
        ("DP more-robust", "Double Pendulum more-robust"),
        ("Airplane", "Airplane continuous"),
        *[(f"VCAS {v}", f"VCAS {v}") for v in (
            "middle-19.5", "middle-22.5", "middle-25.5", "middle-28.5",
            "worst-19.5", "worst-22.5", "worst-25.5", "worst-28.5")],
        ("Attitude Control", "Attitude Control avoid"),
        ("QUAD", "QUAD reach"),
        ("Docking", "Docking constraint, polytope and splitting"),
        ("NAV standard", "NAV standard"),
        ("NAV robust", "NAV robust"),
        ("CartPole", "CartPole reach, the report's set"))])

# the rows of the README tables that are not rows of the paper's table, and why
EXCLUDED = {
    "ISSC01_ISS02": "not in ARCH26", "ISSC01_ISU02": "not in ARCH26", "ISSF01_ISS01": "not in ARCH26",
    "ISSF01_ISU01": "not in ARCH26", "RAND01": "not in ARCH26", "RAND02": "not in ARCH26",
    # variants that are not the problem of the specification (the user, 2026-11-24: only the specification's)
    "Unicycle reach": "the script without the specification's disturbance",
    "Double Pendulum less-robust, the script (no splitting)": "the same problem; the row splits",
    "Docking constraint": "the script's check, which ends UNKNOWN on the specification's set",
    "CartPole reach, the script's set": "the script's smaller initial set, not the specification's",
    "BRKNC01": "the hybrid automaton with the clock; the row is BRKNC01-sampled, as ARCH26's CORA",
    "BRKNP01": "the hybrid automaton with the clock (reach_set_explosion); the row is BRKNP01-sampled",
}

def parse_readme(text):
    """The main table of each results section of the README, as {category: {instance: {column: cell}}},
    and the README's median speedups against the best tool, as {'summary': {category: text}}."""
    out = {"summary": {}}
    for category in CATEGORIES:
        section = text.split(f"## {category} results", 1)[1].split("\n## ", 1)[0]
        lines = [ln for ln in section.splitlines() if ln.startswith("| ")]
        start = next(i for i, ln in enumerate(lines) if ln.startswith("| instance | expected (ARCH26) |"))
        header = cells(lines[start])
        table = {}
        for ln in lines[start + 2:]:
            row = cells(ln)
            if len(row) != len(header):
                break
            table[row[0]] = dict(zip(header, row, strict=True))
        out[category] = table
    # the summary: category, ..., speedup vs best ARCH26 tool (median / geo. mean)
    for ln in text.split("## Summary", 1)[1].split("\n## ", 1)[0].splitlines():
        row = cells(ln) if ln.startswith("| ") else []
        if row and row[0] in CATEGORIES:
            out["summary"][row[0]] = row[4].split("/")[0].strip()
    return out


def cells(line):
    """The cells of a Markdown table row."""
    return [c.strip() for c in line.strip().strip("|").split("|")]


def load_dims(path):
    """The system dimension n of each instance, `{label: n}` (the states of the benchmark's model,
    clocks and constant states not counted; the CSV says what was counted)."""
    with path.open(newline="", encoding="utf-8") as f:
        return {r["instance"]: int(r["n"]) for r in csv.DictReader(f)}


def fmt_dim(n):
    """n with a thin space every three digits from four digits on, as the VNN table."""
    return f"{n:,}".replace(",", r"\,") if n >= 1000 else str(n)


def load_times(path):
    """The other tools' times by instance and tool: {instance: {tool: (time text, note)}}."""
    out = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out.setdefault(row["instance"], {})[row["tool"]] = (row["time"], row["note"])
    return out


def consistency(readme, times):
    """What does not fit: a README row that is neither a row nor excluded, a row or a CSV instance
    that is missing, an unknown tool or note."""
    problems = []
    used = {(c, n) for c, _, n in ROWS}
    for category in CATEGORIES:
        for name in readme[category]:
            if (category, name) not in used and name not in EXCLUDED:
                problems.append(f"  {README}: the {category} row '{name}' is neither in ROWS nor in EXCLUDED")
    for category, _, name in ROWS:
        if name not in readme[category]:
            problems.append(f"  {README}: no {category} row '{name}'")
    # every CSV entry belongs to a row, a known tool and a known note, and is a number
    labels = {label for _, label, _ in ROWS}
    tools = {t for t, _ in ALL_TOOLS}
    for instance, entries in times.items():
        if instance not in labels:
            problems.append(f"  {TIMES}: '{instance}' is no row of the table")
        for tool, (value, note) in entries.items():
            if tool not in tools or (note and note not in (*MARKED, UNSOLVED)):
                problems.append(f"  {TIMES}: '{instance}', '{tool}': unknown tool or note '{note}'")
            if not re.fullmatch(r"\d+(\.\d+)?", value):
                problems.append(f"  {TIMES}: '{instance}', '{tool}': '{value}' is not a time")
    return problems


def first_token(cell):
    """The verdict of a cell without its comment or footnote: '1 (script: 0)' -> '1'."""
    return cell.split()[0] if cell.split() else ""


def number(cell):
    """A time cell of the README without its footnote mark: '0.102 [b]' -> '0.102'."""
    return re.sub(r"\s*\[\w+\]", "", cell).strip()


def natural(text):
    """The key of a natural, case-insensitive sort: digit runs by value, those with a leading zero as
    decimals (HEAT01 < HEAT02, W001 < W005 < W01, middle-19.5 < middle-22.5)."""
    return [(1, float("0." + part) if part[0] == "0" and len(part) > 1 else int(part)) if part.isdigit()
            else (0, part) for part in re.split(r"(\d+)", text.lower()) if part]


def table_row(category, label, readme_row, entries):
    """One row: the tools' cells, CORA.cpp's, the bold one and the speedup."""
    cpp_time = number(readme_row["CORA.cpp [s]"])
    expected = first_token(readme_row["expected (ARCH26)"])
    verdict = first_token(readme_row["CORA.cpp"])
    # a verdict counts if expected, or if verified where the expected one is unknown or missing (Docking)
    cpp_counts = verdict not in ("U", "-") and (verdict == expected
                                                or (expected in ("-", "U") and verdict in ("V", "1")))
    # the shown tools with a solution take part in the bold time and the speedup
    entries = {tool: entries[tool] for tool, _ in TOOLS if tool in entries and entries[tool][1] != UNSOLVED}
    counted = [float(t) for t, note in entries.values() if not note]
    best_other = min(counted) if counted else None
    fastest = min(counted + ([float(cpp_time)] if cpp_counts else []), default=None)
    speedup = best_other / float(cpp_time) if cpp_counts and best_other is not None else None
    # each tool's cell, bold where it is the fastest counted time
    tool_cells = []
    for tool, _ in TOOLS:
        if tool not in entries:
            tool_cells.append("--")
            continue
        value, note = entries[tool]
        tool_cells.append(cell(value, MARK if note in MARKED else "", not note and float(value) == fastest))
    # the tools with the fastest counted time, for the summary table
    winners = [tool for tool, _ in TOOLS if tool in entries and not entries[tool][1]
               and float(entries[tool][0]) == fastest]
    if cpp_counts and float(cpp_time) == fastest:
        winners.append("CORA++")
    return {"category": category, "label": label, "tools": tool_cells, "speedup": speedup, "winners": winners,
            "cpp": cell(cpp_time, "", float(cpp_time) == fastest) if cpp_counts else "--"}


def cell(value, mark, bold):
    """A time as printed, bold if it is the fastest, with its mark."""
    text = rf"\textbf{{{value}}}" if bold else value
    return text + (rf"\textsuperscript{{{mark}}}" if mark else "")


def fmt_speedup(x):
    """Two significant digits: 159 -> 160, 2.26 -> 2.3, 0.0324 -> 0.032, 0.997 -> 1.0."""
    digits = 1 - math.floor(math.log10(x))
    if round(x, digits) >= 10 ** (2 - digits):
        digits -= 1
    rounded = round(x, digits)
    return f"{rounded:.{digits}f}" if digits > 0 else f"{int(rounded)}"


def render(rows, dims):
    """The LaTeX of the table: a longtable in booktabs style, the notes below it."""
    ncols = len(TOOLS) + 4
    # CORA++ spans its time and speedup below a partial rule; the bold headers sit on their row
    header = (" & " * (len(TOOLS) + 1) + r" & \multicolumn{2}{c@{}}{\textbf{CORA++}} \\"
              + "\n" + rf"\cmidrule(l){{{ncols - 1}-{ncols}}}" + "\n"
              + r"\textbf{Instance} & \textbf{$n$} & " + " & ".join(rf"\textbf{{{h}}}" for _, h in TOOLS)
              + r" & Time & Speedup \\")
    out = [
        f"% Generated by {Path(__file__).relative_to(REPO).as_posix()} from {README} and {TIMES};",
        "% do not edit. Needs longtable and booktabs; the caption is the paper's own",
        "% (scripts/paper/sync_paper.py keeps it).",
        r"\begingroup",
        r"\scriptsize",  # as the VNN table: with n the columns no longer fit at footnotesize
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\setlength{\LTcapwidth}{\linewidth}",
        r"\begin{longtable}{@{}l" + "r" * (ncols - 1) + "@{}}",
        # the label (the caption is the paper's own), the header of the first and every other page, the feet
        r"\label{tab:arch-comp-long}\\",
        r"\toprule", header, r"\midrule", r"\endfirsthead",
        r"\toprule", header, r"\midrule", r"\endhead",
        r"\midrule",
        rf"\multicolumn{{{ncols}}}{{r@{{}}}}{{\textit{{continued on the next page}}}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    # the rows, a rule and the title of the category before each group
    for i, category in enumerate(CATEGORIES):
        if i:
            out.append(r"\midrule")
        out.append(rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{\textit{{{TITLES[category]}}}}} \\")
        for row in rows:
            if row["category"] != category:
                continue
            speedup = "--" if row["speedup"] is None else r"$\times$" + fmt_speedup(row["speedup"])
            cells = [row["label"], fmt_dim(dims[row["label"]]), *row["tools"], row["cpp"], speedup]
            out.append(" & ".join(cells) + r" \\")
    # the mark below the table, if a time has it
    out.append(r"\end{longtable}")
    out.append(r"\par\smallskip\noindent")
    if any(MARK in " ".join(row["tools"]) for row in rows):
        out.append(rf"\textsuperscript{{{MARK}}}~{NOT_COUNTED}")
    out.append(r"\par")
    out.append(r"\endgroup")
    return "\n".join(out) + "\n"


def render_summary(rows):
    """The table of the main body, laid out as the long table: per category how often each tool is the
    fastest, as fastest/instances, and for CORA++ also the median speedup with its quartiles (the instances
    with a speedup)."""
    tools = [t for t, _ in TOOLS]
    ncols = len(tools) + 3
    out = [
        f"% Generated by {Path(__file__).relative_to(REPO).as_posix()} from {README} and {TIMES};",
        "% do not edit. Needs booktabs; the long table is tab:arch-comp-long.",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}l" + "c" * (len(tools) + 2) + "@{}}",
        r"\toprule",
        # the tool names on top (CORA++ spanning its two columns); the row label and the counts below
        " & " + " & ".join(rf"\textbf{{{h}}}" for _, h in TOOLS)
        + r" & \multicolumn{2}{c@{}}{\textbf{CORA++}} \\",
        "".join(rf"\cmidrule(l){{{k}-{k}}}" for k in range(2, ncols - 1)) + rf"\cmidrule(l){{{ncols - 1}-{ncols}}}",
        r"\textbf{Category} & " + " & ".join([r"\#Fastest"] * len(tools)) + r" & \#Fastest & Speedup \\",
        r"\midrule",
    ]
    # one row per category: the counts, then the median speedup and its quartiles
    for category in CATEGORIES:
        mine = [r for r in rows if r["category"] == category]
        wins = [sum(name in r["winners"] for r in mine) for name in [*tools, "CORA++"]]
        values = sorted(r["speedup"] for r in mine if r["speedup"])
        q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive")
        speedup = rf"$\times${fmt_speedup(median)} [{fmt_speedup(q1)}, {fmt_speedup(q3)}]"
        # the tool with the most fastest instances in bold, as the fastest time in the long table
        counts = [rf"\textbf{{{w}/{len(mine)}}}" if w == max(wins) else f"{w}/{len(mine)}" for w in wins]
        # a tool without a time in the category did not take part in it (CROWN-Reach in AFF, NLN): `--'
        took_part = [any(r["tools"][i] != "--" for r in mine) for i in range(len(tools))] + [True]
        counts = [c if part else "--" for c, part in zip(counts, took_part, strict=True)]
        out.append(" & ".join([category, *counts, speedup]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
