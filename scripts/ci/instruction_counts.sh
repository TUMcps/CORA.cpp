#!/usr/bin/env bash
# instruction_counts - builds the library at a base commit and at HEAD, and compares the instruction
#
# counts of tests/performance/micro between them (scripts/ci/instruction_counts.py)
#
# Syntax:
#           scripts/ci/instruction_counts.sh <base commit> [threshold in percent]
#           BUILD_ONLY=1 scripts/ci/instruction_counts.sh <base commit>     builds both, does not compare
#
# Needs:
#           valgrind (or perf), cmake, a compiler; ccache is used when found. Work goes to build/ic-*.
#           Each build uses its own commit's micro-benchmarks (an API change must not break the base build);
#           the benchmarks are compared by name. BUILD_ONLY is for cache.yml: the same builds in the same
#           directories fill the compiler cache that the merge queue's `instructions` job restores.

# Authors:       Claude Sonnet 5.5
# Written:       02-November-2026
# Last update:   14-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

set -euo pipefail

BASE="${1:?usage: instruction_counts.sh <base commit> [threshold]}"
THRESHOLD="${2:-3}"
# a number of jobs: a bare --parallel means unlimited with make, and the runner runs out of memory
JOBS="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$ROOT/build/ic"
LAUNCHER=()
if command -v ccache >/dev/null; then LAUNCHER=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache); fi

# the library of the source tree $1, installed to $WORK/$2, and the micro-benchmarks of $1 against it
build() {
    local source="$1" name="$2"
    cmake -S "$source" -B "$WORK/$name-lib" -DCMAKE_BUILD_TYPE=Release -DCORACPP_NATIVE=OFF \
        -DCORACPP_TORCH=OFF -DCORACPP_PYTHON=OFF "${LAUNCHER[@]}" >/dev/null
    cmake --build "$WORK/$name-lib" --target cora --parallel "$JOBS"
    cmake --install "$WORK/$name-lib" --prefix "$WORK/$name-prefix" >/dev/null
    # a base commit that predates the move of the micro-benchmarks has them in benchmarks/micro
    local micro="$source/tests/performance/micro"
    if [ ! -d "$micro" ]; then micro="$source/benchmarks/micro"; fi
    cmake -S "$micro" -B "$WORK/$name-micro" -DCMAKE_PREFIX_PATH="$WORK/$name-prefix" >/dev/null
    cmake --build "$WORK/$name-micro" --parallel "$JOBS"
}

# a fresh work directory; the base commit is checked out beside HEAD and removed on exit
rm -rf "$WORK"
git -C "$ROOT" worktree prune
mkdir -p "$WORK"
trap 'git -C "$ROOT" worktree remove --force "$WORK/base-source" 2>/dev/null || true' EXIT
git -C "$ROOT" worktree add --detach "$WORK/base-source" "$BASE" >/dev/null
base_micro="$WORK/base-source/tests/performance/micro"
if [ ! -d "$base_micro" ]; then base_micro="$WORK/base-source/benchmarks/micro"; fi
if [ ! -f "$WORK/base-source/scripts/cmake/install.cmake" ] || [ ! -d "$base_micro" ]; then
    echo "instruction_counts: $BASE has no install tree or micro-benchmarks; nothing to compare with"
    exit 0
fi
build "$WORK/base-source" base
build "$ROOT" head
if [ -n "${BUILD_ONLY:-}" ]; then exit 0; fi
(cd "$ROOT" && python3 "$ROOT/scripts/ci/instruction_counts.py" --threshold "$THRESHOLD" \
    --base "$WORK/base-micro/micro" --head "$WORK/head-micro/micro" --accept-from "$BASE")

# ----------------------------------------  END OF CODE  ----------------------------------------- #
