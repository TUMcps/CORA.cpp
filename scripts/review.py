"""review - pick a file whose author block reads `Reviewed: ---`, open it, record a human review

A random file still to review (C++, Python, shell, CMake, .def; no unit test unless asked for) opens
in VS Code; [g]ood stamps `Reviewed: DD-Month-YYYY (Name)` with the git user's name, [w]rong prints
a pre-filled GitHub issue link, [m]inor does both (accepted as it is, but worth an issue), [s]kip
goes on, [q]uit stops. The block is read and written in the layout of scripts/ci/layout.py.

Syntax:
          python scripts/review.py [--any] [--in FRAGMENT] [--kind cpp|python|other] [--main] [--updated] [--commit]
          python scripts/review.py --tests [--any] [--in FRAGMENT] [--kind cpp|python|other] [--updated] [--commit]
          python scripts/review.py --status
          python scripts/review.py --self-test

Options:
          --any - every file, reviewed or not
          --in - only paths containing FRAGMENT
          --kind - one kind of file
          --main - only the main types (a file of src/ or include/ named as its folder, as zonotope.cpp)
          --tests - only the unit tests (the files under tests/, the micro-benchmarks of tests/performance
            included), which are left out otherwise
          --updated - only reviewed files whose `Last update:` is later than their last review, with the
            diff since the review day ([g]ood adds a review line below the old one)
          --commit - commits each stamp
          --status - the share reviewed: overall and toward the goal without the unit tests, the unit
            tests on a line of their own, and per top folder

Exit code:
          0, or 1 with what is wrong (an unknown argument, a failed self-test).

See also: scripts/ci/layout.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   04-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import datetime
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import layout  # noqa: E402


ISSUES = "https://github.com/TUMcps/CORA.cpp/issues/new"
GOAL = 0.05  # the share of files a human should have reviewed
KINDS = ("cpp", "python", "other")


def main(argv):
    a = list(argv)
    # a mistyped flag would otherwise silently review from every file
    known = {"--any", "--in", "--kind", "--main", "--tests", "--updated", "--commit", "--status", "--self-test"}
    bad = [x for i, x in enumerate(a) if x not in known and (i == 0 or a[i - 1] not in ("--in", "--kind"))]
    if bad or ("--kind" in a and value_of(a, "--kind") not in KINDS):
        print(f"unknown argument(s): {' '.join(bad) or '--kind ' + str(value_of(a, '--kind'))}; "
              "see the docstring of scripts/review.py")
        return 1
    if "--main" in a and "--tests" in a:
        print("--main and --tests exclude each other: the main types are files of src/ and include/")
        return 1
    if "--self-test" in a:
        return self_test()
    if "--status" in a:
        return status()
    # the files to review, in random order, stamped with the git user's name
    cands = units("--any" in a, value_of(a, "--in"), value_of(a, "--kind"), "--updated" in a, "--main" in a,
                  "--tests" in a)
    random.shuffle(cands)
    name = git("config", "user.name") or "Unknown"
    if name.startswith("Claude"):
        print("review.py records human reviews; the git user is a model")
        return 1
    done = 0
    # one file at a time: open it, show what changed since its review, ask
    for item in cands:
        f, rel = item.f, item.rel
        text = f.read_text(encoding="utf-8")
        lines = text.split("\n")
        open_file(f, block_state(lines, prefix_of(rel), item.lo, item.hi)[0])
        print(item.label())
        # a function of basic.cpp is shown alone, as the part to review
        if item.name:
            print("\n".join(lines[item.lo:item.hi]))
        dates = updated_since_review(lines, prefix_of(rel), item.lo, item.hi)
        if dates:
            review_diff(rel, *dates)
        ans = ask()
        if ans == "q":
            break
        # minor: accepted as it is, so it is stamped, but worth an issue
        if ans in ("g", "m"):
            new = add_review(text, prefix_of(rel), f"{today()} ({name})", item.lo, item.hi)
            assert valid(new, prefix_of(rel), item.lo, item.hi), rel
            write_like(f, new)
            done += 1
            if "--commit" in a:
                subprocess.run(["git", "add", rel], cwd=ROOT, check=False)
                subprocess.run(["git", "commit", "-q", "-m", f"Review {rel}"], cwd=ROOT, check=False)
        if ans in ("w", "m"):
            print(issue_link("Review (minor)" if ans == "m" else "Review", item.label()))
    print(f"reviewed this run: {done} files")
    return status()


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def value_of(a, flag):
    """The value after `flag` in the arguments, or None."""
    return a[a.index(flag) + 1] if flag in a and a.index(flag) + 1 < len(a) else None


def prefix_of(rel):
    """The comment sign and blank before an author block line of the file, or None for a file
    without an author block."""
    style = layout.style_of(rel)
    return None if style is None else ("# " if style == "doc" else style + " ")


def kind_of(rel):
    """cpp, python or other (shell, CMake, .def)."""
    return {"cpp": "cpp", "py": "python"}.get(layout.language(rel), "other")


def block_state(lines, prefix, lo=0, hi=None):
    """(index of the `Reviewed:` line, number of review entries) of the author block, or None. The
    block is the first in lines[lo:hi] (the top of the file, or one function of a basic.cpp):
    `Last update:` right above `Reviewed:`."""
    head, upd = prefix + "Reviewed:", prefix + "Last update:"
    cont = re.compile(re.escape(prefix) + " " * layout.FIELD_COLUMN + r"\d")
    for i in range(max(lo, 1), min(len(lines), hi if hi is not None else lo + 200)):
        line = lines[i]
        if line.startswith(head) and lines[i - 1].startswith(upd):
            if line[len(prefix):].split(":", 1)[1].strip() == "---":
                return i, 0
            n = 1
            while i + n < len(lines) and cont.match(lines[i + n]):
                n += 1
            return i, n
    return None


def entries(lines, prefix, i, n):
    """The review entries of the block whose `Reviewed:` line is `i`, oldest first."""
    first = lines[i][len(prefix):].split(":", 1)[1].strip()
    return [first] + [lines[i + k].strip() if not prefix else lines[i + k][len(prefix):].strip()
                      for k in range(1, n)]


def add_review(text, prefix, entry, lo=0, hi=None):
    """The text with `entry` recorded: in place of `---`, else on a line below the last entry. Only
    the block in lines[lo:hi] is stamped."""
    lines = text.split("\n")
    st = block_state(lines, prefix, lo, hi)
    if st is None:
        raise ValueError("no author block")
    i, n = st
    if n == 0:
        lines[i] = prefix + "Reviewed:".ljust(layout.FIELD_COLUMN) + entry
    else:
        lines.insert(i + n, prefix + " " * layout.FIELD_COLUMN + entry)
    return "\n".join(lines)


def valid(text, prefix, lo=0, hi=None):
    """Whether the block's entries are `---` or DD-Month-YYYY (Name) of humans (layout.py's rule)."""
    lines = text.split("\n")
    st = block_state(lines, prefix, lo, hi)
    if st is None:
        return False
    if st[1] == 0:
        return True
    for e in entries(lines, prefix, *st):
        m = layout.REVIEW.match(e)
        if not m or not layout.parse_date(m.group(1)) or m.group(2).startswith("Claude"):
            return False
    return True


def to_date(text):
    """The date of DD-Month-YYYY, or None."""
    t = layout.parse_date(text)
    return datetime.date(*t) if t else None


def review_dates(lines, prefix, lo=0, hi=None):
    """The dates of the block's review entries, oldest first ([] when unreviewed)."""
    st = block_state(lines, prefix, lo, hi)
    if not st or st[1] == 0:
        return []
    return [to_date(e.split(" (")[0]) for e in entries(lines, prefix, *st)]


def updated_since_review(lines, prefix, lo=0, hi=None):
    """(date of the last review, date of `Last update:`) if the update is later, else None; an
    update on the review's own day is indistinguishable and passes."""
    st = block_state(lines, prefix, lo, hi)
    if not st or st[1] == 0:
        return None
    rev = review_dates(lines, prefix, lo, hi)[-1]
    upd = to_date(lines[st[0] - 1][len(prefix):].split(":", 1)[1])
    return (rev, upd) if rev and upd and upd > rev else None


def review_diff(rel, rev, upd):
    """Print the diff of `rel` from the first commit of the review day (the last one before it if
    that day has none) to the last commit of the update day, along the first parents."""
    walk = ("rev-list", "--first-parent")
    first = git(*walk, "--reverse", f"--since={rev} 00:00:00", f"--until={rev} 23:59:59",
                "HEAD").split("\n")[0] or git(*walk, "-1", f"--before={rev} 00:00:00", "HEAD")
    last = git(*walk, "-1", f"--before={upd} 23:59:59", "HEAD")
    print(f"updated {upd:%d-%B-%Y} since the review of {rev:%d-%B-%Y}: "
          f"git diff {first[:9]} {last[:9]} -- {rel}", flush=True)
    color = "--color=always" if sys.stdout.isatty() else "--color=never"
    subprocess.run(["git", "--no-pager", "diff", color, first, last, "--", rel], cwd=ROOT, check=False)


def tracked():
    """The tracked files with an author block layout, as paths."""
    return [ROOT / p for p in git("ls-files").split("\n") if p and prefix_of(p) is not None]


def is_test(rel):
    """A unit test: a file under tests/."""
    return rel.startswith("tests/")


def is_main_type(rel):
    """A main type: a file of src/ or include/ named as its folder (the class's own file, as
    src/cont_set/zonotope/zonotope.cpp, or a group's, as include/cora/cont_dynamics/cont_dynamics.h)."""
    p = Path(rel)
    return p.parts[0] in ("src", "include") and p.stem == p.parent.name


class Item:
    """One thing to review: a file, or one function of a basic.cpp or operators.cpp (the lines
    [lo, hi) of the file, its banner first), which has its own author block and review stamp."""

    def __init__(self, f, rel, lo=0, hi=None, name=None):
        self.f, self.rel, self.lo, self.hi, self.name = f, rel, lo, hi, name

    def label(self):
        return self.rel + (f" ({self.name})" if self.name else "")


def items_of(f, lines):
    """The review items of a file: itself, or each function of a basic.cpp and operators.cpp."""
    rel = f.relative_to(ROOT).as_posix()
    if layout.is_per_function_file(rel):
        return [Item(f, rel, head, stop, layout.BANNER.match(lines[head]).group(1))
                for head, _, stop in layout.function_sections(lines)]
    return [Item(f, rel)]


def units(any_, frag, kind, updated, main=False, tests=False):
    """The items still to review (every one with `any_`, only those updated since their review with
    `updated`, only main types with `main`), filtered by a path fragment and a kind; only the unit
    tests with `tests`, else none of them."""
    out = []
    for f in tracked():
        rel = f.relative_to(ROOT).as_posix()
        if (frag and frag not in rel) or (kind and kind_of(rel) != kind) or not f.exists() \
                or (main and not is_main_type(rel)) or is_test(rel) != tests:
            continue
        lines = f.read_text(encoding="utf-8").split("\n")
        for item in items_of(f, lines):
            st = block_state(lines, prefix_of(rel), item.lo, item.hi)
            if st is None:
                continue
            if updated_since_review(lines, prefix_of(rel), item.lo, item.hi) if updated else (any_ or st[1] == 0):
                out.append(item)
    return out


def open_file(f, line):
    """Open the file in VS Code at the `Reviewed:` line, or print where it is."""
    code = shutil.which("code")  # on Windows `code.cmd`, which only its full path launches
    if code:
        subprocess.run([code, "-g", f"{f}:{line + 1}"], check=False)
    else:
        print(f"open: {f}:{line + 1}")


def ask():
    """The answer's first letter; Ctrl-C or the end of input quits, so the status still prints."""
    try:
        return input("[g]ood / [m]inor / [w]rong / [s]kip / [q]uit: ").strip().lower()[:1]
    except (EOFError, KeyboardInterrupt):
        print()
        return "q"


def issue_link(kind, rel):
    """A new-issue link with the title and body filled in; nothing is sent."""
    body = f"File: {rel}\nCommit: {git('rev-parse', 'HEAD')}\n\nWhat is wrong:\n"
    return (ISSUES + "?title=" + urllib.parse.quote(f"{kind}: {rel}") + "&body=" + urllib.parse.quote(body))


def status():
    """The reviewed files overall and per top folder, how many more reach GOAL, how many were
    updated since their review and how many were reviewed today. The unit tests are not part of the
    overall share and the goal; they have a line of their own."""
    t0 = time.perf_counter()
    per, updated, today_, mrev, mtot, trev, ttot = {}, 0, 0, 0, 0, 0, 0
    now = datetime.date.today()
    for f in tracked():
        rel = f.relative_to(ROOT).as_posix()
        if not f.exists():
            continue
        lines = f.read_text(encoding="utf-8").split("\n")
        # a file is one item, a function of a basic.cpp or operators.cpp is one too
        for item in items_of(f, lines):
            st = block_state(lines, prefix_of(rel), item.lo, item.hi)
            if st is None:
                continue
            # per top folder, the main types and the reviews updated or done today
            top = rel.split("/")[0] if "/" in rel else "(root)"
            rev, tot = per.get(top, (0, 0))
            per[top] = (rev + (st[1] > 0), tot + 1)
            # a unit test counts only on its own line
            if is_test(rel):
                trev, ttot = trev + (st[1] > 0), ttot + 1
                continue
            mtot += is_main_type(rel)
            mrev += is_main_type(rel) and st[1] > 0
            updated += updated_since_review(lines, prefix_of(rel), item.lo, item.hi) is not None
            today_ += now in review_dates(lines, prefix_of(rel), item.lo, item.hi)
    # the totals, the goal and one row per folder
    rev = sum(r for r, _ in per.values()) - trev
    tot = sum(t for _, t in per.values()) - ttot
    goal = math.ceil(GOAL * tot)
    w = len(str(tot + ttot))

    def row(name, a, b, note=""):
        print(f"  {name:<12}{a:>{w}} / {b:>{w}}   {note}".rstrip())

    def pct(a, b):
        return f"{100 * a / max(1, b):5.1f} %"
    # the table: overall, main types, the goal, the updates, today, then per folder
    print("-" * 52)
    print(f"Files and functions with an author block (read in {time.perf_counter() - t0:.1f} s)")
    print("Without the unit tests")
    row("Reviewed", rev, tot, pct(rev, tot))
    row("Main types", mrev, mtot, pct(mrev, mtot))
    row(f"Goal {GOAL:.0%}", rev, goal, f"{goal - rev} to go" if goal > rev else "reached")
    row("Updated", updated, rev, f"{updated} to review again" if updated else "none needs another review")
    row("Today", today_, rev)
    row("Unit tests", trev, ttot, pct(trev, ttot))
    print("Per folder")
    for top, (r, t) in sorted(per.items()):
        row(top, r, t, pct(r, t))
    print("-" * 52)
    return 0


def write_like(f, text):
    """Write `text` to `f` with the line endings `f` has now (a Windows checkout may hold CRLF)."""
    crlf = b"\r\n" in f.read_bytes()
    with open(f, "w", encoding="utf-8", newline="\r\n" if crlf else "\n") as h:
        h.write(text)


def git(*a):
    """The stripped output of a git command in the repository."""
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def today():
    """Today as DD-Month-YYYY."""
    return datetime.date.today().strftime("%d-%B-%Y")


def self_test():
    """Stamp copies of a C++, a Python and a shell file and the functions of a basic.cpp, and check them."""
    block = ["Authors:       Claude Opus 5.5", "Written:       16-August-2026",
             "Last update:   04-September-2026", "Reviewed:      ---"]
    cases = {"t.cpp": "\n".join(["// t - a test", ""] + ["// " + x for x in block]) + "\n\nint x;\n",
             "t.py": '"""t - a test\n"""\n\n' + "\n".join("# " + x for x in block) + '\n\nx = 1\n',
             "t.sh": "#!/bin/bash\n" + "\n".join(["# t - a test", ""] + ["# " + x for x in block]) + "\n"}
    with tempfile.TemporaryDirectory() as d:
        for name, base in cases.items():
            p = prefix_of(name)
            (Path(d) / name).write_text(base, encoding="utf-8")
            assert block_state(base.split("\n"), p)[1] == 0 and valid(base, p), name
            t1 = add_review(base, p, "02-September-2026 (Tobias Ladner)")
            t2 = add_review(t1, p, "13-October-2026 (Tobias Ladner)")
            assert valid(t1, p) and valid(t2, p), name
            assert block_state(t2.split("\n"), p)[1] == 2, name
            assert not valid(t2.replace("(Tobias Ladner)", "(Claude Opus 5.5)"), p), name
            assert p + " " * layout.FIELD_COLUMN + "13-October-2026 (Tobias Ladner)" in t2.split("\n"), name
            # updated 04-September after a 02-September review; the 13-October one covers it
            assert updated_since_review(t1.split("\n"), p) == (datetime.date(2026, 9, 2),
                                                               datetime.date(2026, 9, 4)), name
            assert updated_since_review(t2.split("\n"), p) is None, name
            # the layout check of the library accepts the stamped block
            if name != "t.sh":
                found = layout.read_header(t2.split("\n"), layout.style_of(name))
                assert any(x.startswith("Reviewed:      02-September-2026") for b in found for x in b.texts), name
    # the functions of a basic.cpp are reviewed one by one: a stamp lands in its own block only
    fn = lambda n: [layout.banner(n)] + ["// " + x for x in block] + ["", "int f();", "", ""]  # noqa: E731
    text = "\n".join(["// MAIN"] + fn("a") + fn("b"))
    lines = text.split("\n")
    first, second = (1, 10), (10, 19)
    stamped = add_review(text, "// ", "02-September-2026 (Tobias Ladner)", *second)
    new = stamped.split("\n")
    assert block_state(new, "// ", *first)[1] == 0 and block_state(new, "// ", *second)[1] == 1, "functions"
    assert block_state(lines, "// ", *second)[1] == 0, "functions"
    # the main types are the class files of src/ and include/, no test or script
    sel = {u.rel for u in units(True, None, None, False, main=True)}
    assert {"src/cont_set/zonotope/zonotope.cpp", "include/cora/cont_set/zonotope/zonotope.h"} <= sel, sel
    assert not any(x.split("/")[0] not in ("src", "include") for x in sel), sel
    # the members of a class (basic.cpp, operators.cpp) are items of their own, not main types
    assert not any(x.endswith(("/basic.cpp", "/operators.cpp", "/conversions.cpp")) for x in sel), sel
    # the unit tests are picked only when asked for, and then only they
    assert not any(is_test(u.rel) for u in units(True, None, None, False)), "tests by default"
    tests = units(True, None, None, False, tests=True)
    assert tests and all(is_test(u.rel) for u in tests), "--tests"
    # each function of a basic.cpp is an item of its own, labelled with its name
    body = [layout.marker("MAIN"), ""] + fn("a") + fn("b") + [layout.marker("END")]
    path = ROOT / "src" / "cont_set" / "zonotope" / "basic.cpp"
    labels = [i.label() for i in items_of(path, ["// x", ""] + body)]
    assert labels == ["src/cont_set/zonotope/basic.cpp (a)", "src/cont_set/zonotope/basic.cpp (b)"], labels
    print("review.py self-test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

# ----------------------------------------  END OF CODE  ----------------------------------------- #
