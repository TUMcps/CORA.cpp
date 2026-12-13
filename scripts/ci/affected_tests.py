"""affected_tests - which ctest tests a change can affect, as a regex for `ctest -R`.

Syntax:
          python scripts/ci/affected_tests.py <base> <head>      the files changed between two commits
          python scripts/ci/affected_tests.py --files a.cpp b.h  the given files
          python scripts/ci/affected_tests.py --torch <base> <head>   true or false: does the change need the
                                                                 libtorch runs (torch-tests, python-torch-tests)?
          python scripts/ci/affected_tests.py --units <base> <head>   the translation units to measure the
                                                                 changed lines with (line-coverage.yml)
          python scripts/ci/affected_tests.py --since <base>     the files changed since <base> in the working
                                                                 tree: committed, uncommitted and untracked
          python scripts/ci/affected_tests.py --quick            the regex of the slow tests, for `ctest -E`

Output:
          a regex such as ^(sets/zonotope/test_zonotope_plus|conventions)(:[a-z]+)?$, or ALL (run every
          test), or NONE (nothing to run: the change is documentation only). --units: the library sources and
          C++ tests that are or include a changed C++ file, separated by `;` (a CMake list), or ALL or NONE.
          --quick: `^(a|b|...)$`, the ctest names that scripts/ci/test_times.txt times at SLOW_SECONDS or more
          (nothing matches if none is that slow). The quick selection of scripts/check_local.py is
          `ctest -R <the selection> -E <this> -LE benchmark`; the slow tests are left to CI.

Method:
          the #include graph of src/, include/, tests/ and examples/ gives, for every test and
          example, the files it depends on. A source file of the library is a dependency of every
          test that includes one of its own headers (the stem's header, else the headers of its
          mirrored include folder). A change to the tensor, the backends, the public global headers,
          the build (CMake, presets), CI, or to a file this script knows nothing about runs ALL.
"""

# Authors:       Claude Opus 5.5
# Written:       02-November-2026
# Last update:   09-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import os
import re
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("revisions", nargs="*", help="<base> <head>")
    parser.add_argument("--files", nargs="+", help="changed files instead of two commits")
    parser.add_argument("--torch", action="store_true", help="print true or false: do the libtorch runs apply?")
    parser.add_argument("--since", metavar="BASE", help="print the files changed since BASE, working tree included")
    parser.add_argument("--quick", action="store_true", help="print the regex of the slow tests (ctest -E)")
    parser.add_argument("--units", action="store_true", help="print the translation units that see a changed file")
    args = parser.parse_args()
    if args.quick:
        print(slow_regex())
        return
    if args.since:
        print("\n".join(changed_since(args.since)))
        return
    # the changed files: given, or the diff of two commits
    if args.files:
        changed = args.files
    elif len(args.revisions) == 2:
        changed = changed_files(*args.revisions)
    else:
        parser.error("give <base> <head> or --files")

    # the file contents, for the #include graph
    def read(name):
        with open(os.path.join(ROOT, name), encoding="utf-8", errors="replace") as handle:
            return handle.read()

    if args.torch:
        print("true" if needs_torch(changed) else "false")
        return
    if args.units:
        print(units(changed, list_files(), read))
        return
    print(select(changed, list_files(), read))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

SOURCE_DIRS = ("src", "include", "tests", "examples")

INCLUDE_ROOTS = ("include", "src", "tests")  # where a quoted include is looked up after its own folder

INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]', re.M)

# Changes that can affect anything: shared code, the build, the CI itself.
ALL_PATTERNS = (r"^src/global/(tensor|backend)/", r"^include/cora/global/", r"(^|/)CMakeLists\.txt$",
                r"\.cmake$", r"\.cmake\.in$", r"^CMakePresets\.json$", r"^\.github/", r"^scripts/ci/",
                r"^include/cora/config\.h\.in$", r"^tests/testing\.h$", r"^scripts/environment\.yml$",
                r"^scripts/requirements.*\.txt$", r"^scripts/gen_docs\.cpp$")

# Changes no test of the core presets can see: documentation, other examples, the paper.
NO_TEST_PATTERNS = (r"\.md$", r"^docs/", r"^LICENSE", r"^\.gitignore$",
                    r"^tests/performance/", r"^examples/(matlab|benchmarks|data)/",
                    r"^scripts/paper/")

# What the libtorch runs of CI cannot see; anything else, a new or unknown file included, runs them.
NO_TORCH_PATTERNS = NO_TEST_PATTERNS + (r"^scripts/(ci|coverage)/",
                                        r"^tests/global/test_[^/]+\.py$")

CPP_SUFFIXES = (".cpp", ".h")

SLOW_SECONDS = 10.0  # a test of at least this time (scripts/ci/test_times.txt) is not in the quick selection

TIMES = "scripts/ci/test_times.txt"

BACKEND_COPY = "(:[a-z]+)?"  # the suffix of a test's run on another backend (CMakeLists.txt)


def list_files():
    """Every C++ and Python file of the source folders, relative to ROOT with forward slashes."""
    files = []
    for folder in SOURCE_DIRS:
        for directory, _, names in os.walk(os.path.join(ROOT, folder)):
            for name in names:
                if name.endswith(CPP_SUFFIXES + (".py", ".in")):
                    files.append(os.path.relpath(os.path.join(directory, name), ROOT).replace(os.sep, "/"))
    return sorted(files)


def resolve(include, owner, files):
    """The file a #include names, or None (system headers, the generated cora/config.h resolves to its template)."""
    candidates = [os.path.normpath(os.path.join(os.path.dirname(owner), include))]
    candidates += [os.path.normpath(os.path.join(root, include)) for root in INCLUDE_ROOTS]
    for candidate in candidates:
        candidate = candidate.replace(os.sep, "/")
        for name in (candidate, candidate + ".in"):
            if name in files:
                return name
    return None


def includes_of(files, read):
    """{file: the files it includes directly}."""
    known = set(files)
    graph = {}
    for name in files:
        if name.endswith(CPP_SUFFIXES):
            found = (resolve(i, name, known) for i in INCLUDE.findall(read(name)))
            graph[name] = {f for f in found if f and f != name}
    return graph


def own_headers(source, files):
    """The public headers a library source file implements: its stem's header, else its folder's."""
    parts = source.split("/")[1:-1]  # src/<parts>/<stem>.cpp
    parts = [p for p in parts if p != "private"]
    stem = os.path.splitext(source.split("/")[-1])[0]
    folder = "include/cora/" + "/".join(parts)
    parent = "include/cora/" + "/".join(parts[:-1])
    stems = [f"{folder}/{stem}.h", f"{parent}/{stem}.h", f"{parent}/{parts[-1]}.h" if parts else "",
             os.path.splitext(source)[0] + ".h"]  # the last: a private header next to its source
    for header in stems:
        if header in files:
            return {header}
    return {f for f in files if f.endswith(".h") and os.path.dirname(f) == folder.rstrip("/")}


def test_name(source):
    """The ctest name tests/CMakeLists-style: tests/<folder>/<name>.cpp -> <folder>/<name>."""
    return os.path.splitext(source[len("tests/"):])[0]


def tests_of(files):
    """{ctest name: the root file of the test}."""
    found = {"conventions": "tests/global/test_coding_conventions.py"}
    for f in files:
        if f.startswith("tests/") and re.search(r"/test_[^/]+\.(cpp|py)$", f) and not f.startswith(
                ("tests/python/", "tests/global/test_coding_conventions.py")):
            found[test_name(f)] = f
        elif re.match(r"^examples/cpp/example_[^/]+\.cpp$", f):
            found["examples/" + os.path.splitext(os.path.basename(f))[0]] = f
    return found


def dependencies(files, read):
    """{ctest name: every file it depends on, itself included}."""
    graph = includes_of(files, read)
    sources = [f for f in graph if f.startswith("src/") and f.endswith(".cpp") and "/python/" not in f]
    provides = {s: own_headers(s, set(files)) for s in sources}

    def closure(roots, only=""):
        seen, stack = set(), list(roots)
        while stack:
            f = stack.pop()
            if f not in seen and f.startswith(only):
                seen.add(f)
                stack.extend(graph.get(f, ()))
        return seen

    result = {}
    for name, root in tests_of(files).items():
        visible = closure([root])  # what the test can name: a library source joins through these
        deps = set(visible)
        joined = set()
        while True:
            more = {s for s in sources if s not in joined and provides[s] & visible}
            if not more:
                break
            joined |= more
            for source in more:  # its private headers and what they include, its public includes as leaves
                private = closure([source], "src/")
                visible |= private
                deps |= private | graph[source]
        result[name] = deps
    return result


def matches(patterns, path):
    return any(re.search(p, path) for p in patterns)


def select(changed, files, read):
    """ALL, NONE or a regex of the ctest names affected by the changed files."""
    changed = [c for c in changed if not matches(NO_TEST_PATTERNS, c)]
    if any(matches(ALL_PATTERNS, c) for c in changed):
        return "ALL"
    known = set(files)
    deps = dependencies(files, read)
    chosen = set()
    for c in changed:
        if c.startswith(("tests/python/", "examples/python/", "examples/vnncomp/")) or c == "scripts/run_example.py":
            chosen.add("python")
        elif c not in known:
            return "ALL"  # deleted, renamed or unknown: be safe
        else:
            if c.startswith(("src/", "include/")):
                chosen.add("python")  # the Python package wraps the whole library
            if c.startswith(("include/", "tests/install/")):
                chosen.add("install/consumer")
            chosen |= {t for t, d in deps.items() if c in d}
    if not chosen:
        return "NONE"
    chosen.add("conventions")
    # an oracle test's copies on the other backends (`<name>:eigen`) follow the test
    return "^(" + "|".join(sorted(re.escape(t) for t in chosen)) + ")" + BACKEND_COPY + "$"


def units(changed, files, read):
    """ALL, NONE or the `;`-separated library sources and C++ tests whose #include closure holds a
    changed C++ file of src/, include/ or tests/ (the files line-coverage.yml compiles with counters)."""
    changed = [c for c in changed if not matches(NO_TEST_PATTERNS, c)]
    if any(matches(ALL_PATTERNS, c) for c in changed):
        return "ALL"
    cpp = {c for c in changed if c.startswith(("src/", "include/", "tests/")) and c.endswith(CPP_SUFFIXES)}
    if any(c not in set(files) for c in cpp):
        return "ALL"  # deleted, renamed or unknown: be safe
    # the reverse #include graph, then everything that reaches a changed file
    includers = {}
    for name, included in includes_of(files, read).items():
        for header in included:
            includers.setdefault(header, set()).add(name)
    seen, stack = set(), list(cpp)
    while stack:
        f = stack.pop()
        if f not in seen:
            seen.add(f)
            stack.extend(includers.get(f, ()))
    found = sorted(f for f in seen if f.endswith(".cpp") and (
        (f.startswith("src/") and "/python/" not in f) or re.search(r"^tests/.*/test_[^/]+\.cpp$", f)))
    return ";".join(found) if found else "NONE"


def needs_torch(changed):
    """Does a change touch what the libtorch runs build or test (see NO_TORCH_PATTERNS)? Then CI runs them."""
    return any(not matches(NO_TORCH_PATTERNS, c) for c in changed)


def slow_tests(path=None, limit=SLOW_SECONDS):
    """The ctest names that the times file lists at `limit` seconds or more."""
    names = []
    with open(path or os.path.join(ROOT, TIMES), encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) == 2 and not line.startswith("#") and float(fields[0]) >= limit:
                names.append(fields[1])
    return names


def slow_regex(path=None, limit=SLOW_SECONDS):
    """A regex of exactly the slow tests (`ctest -E`); one that matches nothing if there are none."""
    names = slow_tests(path, limit)
    return "^(" + "|".join(re.escape(n) for n in names) + ")$" if names else "^$"


def changed_since(base):
    """The files that differ from the merge base with `base` in the working tree (committed and uncommitted
    changes, deleted files included) and the untracked ones not ignored by git."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split("\n")

    merge_base = git("merge-base", base, "HEAD")[0]
    names = git("diff", "--name-only", merge_base) + git("ls-files", "--others", "--exclude-standard")
    return sorted({n for n in names if n})


def changed_files(base, head):
    """The files that differ between two commits (merge-base diff, as a pull request shows them)."""
    out = subprocess.run(["git", "diff", "--name-only", f"{base}...{head}"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line]


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
