"""fix_authors - remove the human name from every `Authors:` line (CORA.cpp issue #393)

Syntax:
          fix_authors.py [--check]

Description:
          Removes "Tobias Ladner" from the `Authors:` lines of every tracked file (file author blocks,
          the per-function blocks of basic.cpp and operators.cpp, the `# Authors:` lines of scripts),
          keeping the other names in their order. Where he was the only author, the line names the
          model(s) of the `Co-Authored-By:` trailers of the commit that added the file (history followed
          across moves); without a trailer there, of the earliest commit touching the file that has one.
          `CORA authors:` lines, `Reviewed:` stamps and `Last update:` are left untouched. Idempotent;
          run it again after a rebase. `--check` changes nothing and exits 1 if a file would change.
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import re
import subprocess
import sys


def main():
    # --check only reports; otherwise rewrite the files in place
    check = "--check" in sys.argv
    changed, unresolved = [], []
    for path in git("ls-files", "-z").split("\0"):
        if not path or path == "scripts/ci/fix_authors.py":
            continue
        try:
            text = open(path, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        if HUMAN not in text:
            continue
        new, bad = convert(path, text)
        if bad:
            unresolved.append(path)
        if new != text:
            changed.append(path)
            if not check:
                open(path, "w", encoding="utf-8", newline="").write(new)
    # report what was (or would be) changed, then what could not be resolved
    for p in changed:
        print(("would change " if check else "changed ") + p)
    for p in unresolved:
        print("UNRESOLVED (no model in the history): " + p)
    return 1 if (check and changed) else 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

HUMAN = "Tobias Ladner"
LINE = re.compile(r"^(?P<head>\s*(?:#|//|\*|--)?\s*Authors:\s+)(?P<names>.*?)(?P<nl>\r?\n?)$")
CACHE = {}
TRAILER = re.compile(r"^Co-Authored-By:\s*(Claude [A-Za-z]+ [\d.]+)\s*<", re.I | re.M)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def models_of(message):
    return list(dict.fromkeys(TRAILER.findall(message)))


def history_models(path):
    """Models of the commit that added `path`; else of the earliest commit with a Claude trailer."""
    if path in CACHE:
        return CACHE[path]
    # the log of the file across renames, oldest commit first
    sep = "\x1e"
    log = git("log", "--follow", "--format=%x1e%H%x1f%B", "--name-status", "--", path)
    commits = [c for c in log.split(sep) if c.strip()][::-1]
    # the commit that added the file, else the first commit with a trailer
    found = []
    # (the oldest entry of the log)
    for c in commits[:1]:
        found = models_of(c)
    if not found:
        for c in commits:
            found = models_of(c)
            if found:
                break
    # remember the answer for the next line of the same file
    CACHE[path] = found
    return found


def convert(path, text):
    out, unresolved = [], False
    for line in text.splitlines(keepends=True):
        m = LINE.match(line)
        if m and HUMAN in m["names"]:
            names = [n.strip() for n in m["names"].split(",") if n.strip() and n.strip() != HUMAN]
            if not names:
                names = history_models(path)
            if not names:
                unresolved = True
            else:
                line = m["head"] + ", ".join(names) + m["nl"]
        out.append(line)
    return "".join(out), unresolved


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
