// test_verify_time_property - VerifyTime against a bitmap of the times
//
// The unverified times are a union of intervals; setdiff, unify, contains, is_intersecting and
// time_until_switch are checked against the same set as a bitmap of the cells of a dyadic grid
// (every endpoint is a multiple of 1/64, so no rounding enters): after a random sequence of
// removals, a cell is in the intervals iff the bitmap has it; the union of random intervals is
// the union of the bitmaps; an interval of the grid hits the intervals iff a cell of it is in the
// bitmap; and the time to the next switch is the distance to the first cell of the other kind.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/verify_time

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kCells = 640; // [0, 10] in cells of 1/64
constexpr double kCell = 1.0 / 64;

using Bitmap = std::vector<bool>;

/// A random interval of the grid, of at least one cell.
std::array<int, 2> interval_of(Rng &rng) {
    const int a = int(rng.uniform(0.0, kCells - 1)), len = 1 + int(rng.uniform(0.0, 60));
    return {a, std::min(a + len, kCells)};
}

/// The intervals of the grid cells [a, b) as the bounds in time.
VerifyTime::Bounds bounds_of(const std::vector<std::array<int, 2>> &cells) {
    VerifyTime::Bounds out;
    for (const auto &c : cells) {
        out.push_back({c[0] * kCell, c[1] * kCell});
    }
    return out;
}

/// The cells of a set of disjoint intervals.
Bitmap bitmap_of(const std::vector<std::array<int, 2>> &cells) {
    Bitmap m(kCells, false);
    for (const auto &c : cells) {
        for (int i = c[0]; i < c[1]; ++i) {
            m[size_t(i)] = true;
        }
    }
    return m;
}

/// Whether a cell (its midpoint) is in the intervals of T.
bool in_cell(const VerifyTime &T, int i) { return T.contains((i + 0.5) * kCell); }

/// The disjoint, sorted cell intervals of a random set: some random intervals, merged.
std::vector<std::array<int, 2>> random_set(Rng &rng, int count) {
    Bitmap m(kCells, false);
    for (int k = 0; k < count; ++k) {
        const auto iv = interval_of(rng);
        for (int i = iv[0]; i < iv[1]; ++i) {
            m[size_t(i)] = true;
        }
    }
    std::vector<std::array<int, 2>> out;
    for (int i = 0; i < kCells; ++i) {
        if (m[size_t(i)] && (i == 0 || !m[size_t(i) - 1])) {
            out.push_back({i, i});
        }
        if (m[size_t(i)]) {
            out.back()[1] = i + 1;
        }
    }
    return out;
}

/// setdiff removes exactly the cells of the removed intervals.
void setdiff_removes_the_cells(Rng &rng) {
    for (int rep = 0; rep < 20; ++rep) {
        VerifyTime T({{0.0, kCells * kCell}});
        Bitmap ref(kCells, true);
        for (int k = 0; k < 12; ++k) {
            const auto iv = interval_of(rng);
            T.setdiff(iv[0] * kCell, iv[1] * kCell);
            for (int i = iv[0]; i < iv[1]; ++i) {
                ref[size_t(i)] = false;
            }
            bool same = true;
            for (int i = 0; i < kCells; ++i) {
                same = same && in_cell(T, i) == ref[size_t(i)];
            }
            check(same, "setdiff: the cells are those of the bitmap");
        }
        // the intervals stay sorted and disjoint
        bool sorted = true;
        for (size_t i = 0; i < T.bounds.size(); ++i) {
            sorted = sorted && T.bounds[i][0] < T.bounds[i][1] &&
                     (i == 0 || T.bounds[i - 1][1] <= T.bounds[i][0]);
        }
        check(sorted, "setdiff: sorted and disjoint");
    }
}

/// unify is the union of the bitmaps, compact keeps the cells.
void unify_is_the_union(Rng &rng) {
    for (int rep = 0; rep < 20; ++rep) {
        std::vector<VerifyTime> parts;
        Bitmap ref(kCells, false);
        for (int p = 0; p < 3; ++p) {
            const auto cells = random_set(rng, 3);
            parts.emplace_back(bounds_of(cells));
            const Bitmap m = bitmap_of(cells);
            for (int i = 0; i < kCells; ++i) {
                ref[size_t(i)] = ref[size_t(i)] || m[size_t(i)];
            }
        }
        const VerifyTime U = VerifyTime::unify(parts);
        bool same = true;
        for (int i = 0; i < kCells; ++i) {
            same = same && in_cell(U, i) == ref[size_t(i)] &&
                   in_cell(U.compact(), i) == ref[size_t(i)];
        }
        check(same, "unify: the union of the bitmaps");
    }
}

/// is_intersecting and time_until_switch against the bitmap.
void queries_match_the_bitmap(Rng &rng) {
    for (int rep = 0; rep < 20; ++rep) {
        const auto cells = random_set(rng, 4);
        const VerifyTime T(bounds_of(cells));
        const Bitmap ref = bitmap_of(cells);
        for (int k = 0; k < 30; ++k) {
            const auto iv = interval_of(rng);
            bool hit = false;
            for (int i = iv[0]; i < iv[1]; ++i) {
                hit = hit || ref[size_t(i)];
            }
            check(T.is_intersecting(iv[0] * kCell, iv[1] * kCell) == hit,
                  "is_intersecting: a cell of the interval is in the bitmap");
        }
        for (int k = 0; k < 30; ++k) {
            // the midpoint of a cell: the next switch is the first cell of the other kind
            const int i = int(rng.uniform(0.0, kCells - 1));
            const bool now = ref[size_t(i)];
            int j = i + 1;
            while (j < kCells && ref[size_t(j)] == now) {
                ++j;
            }
            double t_switch = 0;
            bool inside = false;
            const bool found = T.time_until_switch((i + 0.5) * kCell, t_switch, inside);
            // a switch to "in" after the last cell is not a switch; one to "out" at kCells is
            const bool expected = j < kCells || now;
            check(found == expected, "time_until_switch: found as the bitmap says");
            if (found && expected) {
                check(test::close(t_switch, (j - i - 0.5) * kCell, 1e-12) && inside == now,
                      "time_until_switch: the distance to the first cell of the other kind");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(61);
    setdiff_removes_the_cells(rng);
    unify_is_the_union(rng);
    queries_match_the_bitmap(rng);
    return test::finish("verify_time property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
