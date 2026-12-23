// test_verify_time_property - VerifyTime against a bitmap of the times
//
// The unverified times are a union of intervals; the removals in doubles and on the cells of a grid
// are checked against the same set as a bitmap of the cells of a dyadic grid (every endpoint is a
// multiple of 1/64, so no rounding enters): after a random sequence of removals, a cell is in the
// intervals iff the bitmap has it.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/global/verify_time
// PROPERTY: coracpp/global/verify_time_slivers

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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

/// Whether a cell (its midpoint) is in the intervals of T.
bool in_cell(const VerifyTime &T, int i) {
    const double t = (i + 0.5) * kCell;
    return std::any_of(T.bounds.begin(), T.bounds.end(),
                       [&](const auto &b) { return b[0] <= t && t <= b[1]; });
}

/// Whether the cell i is in the stretches of cells.
bool in_stretch(const std::vector<std::array<std::int64_t, 2>> &U, std::int64_t i) {
    return std::any_of(U.begin(), U.end(), [&](const auto &s) { return s[0] <= i && i < s[1]; });
}

/// setdiff removes exactly the cells of the removed intervals.
void setdiff_removes_the_cells(Rng &rng) {
    for (int rep = 0; rep < 20; ++rep) {
        VerifyTime T({{0.0, kCells * kCell}});
        std::vector<std::array<std::int64_t, 2>> U{{0, kCells}};
        Bitmap ref(kCells, true);
        for (int k = 0; k < 12; ++k) {
            const auto iv = interval_of(rng);
            T.setdiff(iv[0] * kCell, iv[1] * kCell);
            priv_verify_setdiff<std::int64_t>(U, iv[0], iv[1]);
            for (int i = iv[0]; i < iv[1]; ++i) {
                ref[size_t(i)] = false;
            }
            bool same = true;
            for (int i = 0; i < kCells; ++i) {
                same =
                    same && in_cell(T, i) == ref[size_t(i)] && in_stretch(U, i) == ref[size_t(i)];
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

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(61);
    setdiff_removes_the_cells(rng);
    return test::finish("verify_time property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
