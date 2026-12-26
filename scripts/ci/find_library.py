"""find_library - the artifact of a libcora built from the sources of this commit, if a recent run has one

Syntax:
          python scripts/ci/find_library.py NAME

Inputs:
          NAME - the configuration, the start of the artifact's name (library-core)
          GITHUB_REPOSITORY, GITHUB_RUN_ID, GITHUB_TOKEN - set in every job of GitHub Actions

Outputs:
          the outputs of the step, one per line:
          name=NAME-<hash of all that goes into the library>
          run=<the run that has this artifact, else the current one, which has to build it>
          found=true or false

See also: .github/workflows/library.yml
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import hashlib
import json
import os
import subprocess
import sys
import urllib.request


def main():
    name = f"{sys.argv[1]}-{sources_hash()}"
    run = None
    try:
        run = usable_run(artifacts(name))
    except OSError as error:
        # without an answer the library is built, as if there were none
        print(f"find_library: {error}", file=sys.stderr)
    print(f"name={name}")
    print(f"run={run or os.environ.get('GITHUB_RUN_ID', '')}")
    print(f"found={'true' if run else 'false'}")
    return 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

# all that the library is made of: its sources, the examples that the generated documentation names, the build
# files, and the workflow that holds the compiler flags of CI
SOURCES = ("src", "include", "examples", "scripts/cmake", "scripts/gen_docs.cpp", "scripts/coralean.cmake",
           "CMakeLists.txt", "CMakePresets.json", ".github/workflows/build.yml", ".github/workflows/library.yml")


def sources_hash():
    """The hash of the git objects of SOURCES at HEAD."""
    tree = subprocess.run(["git", "ls-tree", "HEAD", *SOURCES], check=True, capture_output=True, text=True).stdout
    return hashlib.sha256(tree.encode()).hexdigest()[:16]


def artifacts(name):
    """The artifacts of this name in the repository, newest first."""
    url = f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts?name={name}&per_page=20"
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                   "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.load(reply)["artifacts"]


def usable_run(found):
    """The run of the first artifact that is still stored and was made by a branch of this repository itself
    (a fork's pull request can upload anything under any name); None if there is none."""
    for artifact in found:
        run = artifact.get("workflow_run") or {}
        own = run.get("repository_id") is not None and run.get("head_repository_id") == run.get("repository_id")
        if own and not artifact.get("expired"):
            return run["id"]
    return None


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
