"""convert_section_spacing - two empty lines above and one below every section line

A section line is a comment such as `// Parameters ------...` or `# Reachability ------...`
(`SECTION` in scripts/ci/layout.py). The script gives it two empty lines above and one below, apart
from the exceptions that `layout.section_gaps` names: none above at the start of a block, and the
spacing of the marker rule right after a marker line. It changes empty lines only and is idempotent;
run it again after a rebase.

Syntax:
          python scripts/ci/convert_section_spacing.py [--check] [FILE ...]

Inputs:
          FILE - the files to convert (default: every tracked C++, Python, shell, CMake and .def file)

Outputs:
          a line per converted file; the files are rewritten in place

Options:
          --check lists what would change and writes nothing

Exit code:
          0 if every file was converted or in the layout already

See also: scripts/ci/layout.py, scripts/ci/convert_docstring_layout.py, docs/CONTRIBUTING.md
"""

# Authors:       Claude Opus 5.5
# Written:       01-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import os
import subprocess
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layout  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    for path in args.files or tracked():
        with open(path, encoding="utf-8", newline="") as handle:
            old = handle.read()
        new = convert(path, old)
        if new != old:
            print(f"{path}: converted")
            if not args.check:
                with open(path, "w", encoding="utf-8", newline="") as handle:
                    handle.write(new)
    return 0


def tracked():
    """The tracked files that can hold a section line."""
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    return [p for p in out if p and (layout.language(p) or layout.other_sign(p))]


def convert(path, text):
    """The text with the empty lines around its section lines set; the other lines stay as they are."""
    lines = text.split("\n")
    lang = layout.language(path)
    gaps = layout.section_gaps(lines, lang)
    if not gaps:
        return text
    out, done = [], 0
    for i, want, above, below in gaps:
        # the lines up to the empty lines above the section line, then the empty lines as wanted
        out += lines[done:max(done, i - above)]
        # a section line right below another keeps the one empty line that the other has below it
        adjacent = want == 1 and done == i
        out += [""] * (above if want is None else 0 if adjacent else want)
        out.append(lines[i])
        # one empty line below, unless the file ends
        end = i + below + 1
        if end < len(lines):
            out.append("")
        done = end if end < len(lines) else i + 1
    out += lines[done:]
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
