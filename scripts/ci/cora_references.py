"""cora_references - the CORA files that cite papers, for the check that CORA.cpp ports them

With --check, the exit code is 1 when scripts/ci/cora_references.txt differs from CORA.

Syntax:
          python3 scripts/ci/cora_references.py <path of CORA> > scripts/ci/cora_references.txt
          python3 scripts/ci/cora_references.py --check <path of CORA>

Inputs:
          CORA - the root folder of the CORA checkout

Outputs:
          the paths (relative to CORA) of the .m files with references, one per line

See also: scripts/ci/layout.py
"""

# Authors:       Claude Opus 5.5
# Written:       22-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import re
import sys


def main(cora, check=False):
    """Print the paths, sorted, one per line; with check, compare them with the stored list."""
    found = []
    # every .m file of CORA except the unit tests, kept when its block has entries
    for folder, _, files in os.walk(cora):
        for name in files:
            full = os.path.join(folder, name)
            rel = os.path.relpath(full, cora)
            if name.endswith(".m") and "unitTests" not in rel and references_of(full):
                found.append(rel)

    # print the list, or compare it with the stored one
    text = "\n".join(sorted(found))
    if not check:
        print(text)
        return 0
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cora_references.txt")) as handle:
        stored = handle.read().strip()
    if stored != text:
        print("scripts/ci/cora_references.txt is out of date: regenerate it with cora_references.py")
        return 1
    return 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def references_of(path):
    """The entry lines of the '% References:' block of a .m file; [] if it has none or only '-'."""
    with open(path, errors="replace") as handle:
        lines = handle.read().split("\n")
    for i, line in enumerate(lines):
        if re.match(r"^%\s*References:\s*$", line):
            block = []
            # the block ends at the first line that is not a comment or is an empty one
            for text in lines[i + 1:]:
                if not text.startswith("%") or not text[1:].strip():
                    break
                block.append(text[1:].strip())
            return [t for t in block if t not in ("-", "---")]
    return []


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--check"]
    sys.exit(main(args[0], check="--check" in sys.argv))

# ----------------------------------------  END OF CODE  ----------------------------------------- #
