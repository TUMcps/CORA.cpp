// select_rows - some rows of a polytope
//
// The result has the inequality rows at rows and the equality rows at eq_rows, in the order given;
// the others go. A polytope in vertex form is converted to halfspaces first (not a batch). The
// empty-set flag stays if every row is kept: a dropped row may be what makes the set empty.
//
// Syntax:
//           Pres = P.select_rows(rows, eq_rows);
//
// Inputs:
//           P - polytope with m inequalities and me equalities
//           rows - the inequality rows to keep, positions in [0, m), 0-based
//           eq_rows - the equality rows to keep, positions in [0, me), 0-based
//
// Outputs:
//           Pres - the polytope of the kept rows, which contains P
//
// Guarantee: outer
//
// See also: select_cols, stack_rows, compact

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the factor rows of a constrained zonotope
// CORA.cpp: coracpp/polytope/factor_rows
// CORALean: ContSet/HPolytope/Float/Operations/Restrict.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether every position is in [0, count).
bool aux_in_range(const std::vector<int64_t> &positions, int64_t count) {
    return std::all_of(positions.begin(), positions.end(),
                       [count](int64_t i) { return i >= 0 && i < count; });
}

/// The rows of M (..., rows, n) and of its offsets o (..., rows) at the positions.
std::pair<Tensor, Tensor> aux_rows(const Tensor &M, const Tensor &o,
                                   const std::vector<int64_t> &positions) {
    if (positions.empty()) {
        return {M.slice(-2, 0, 0), o.slice(-1, 0, 0)};
    }
    return {M.take(positions, -2), o.take(positions, -1)};
}


// Checks ------------------------------------------------------------------------------------------

/// Fails if a position is outside the rows of the halfspaces.
void aux_require_in_range(const std::vector<int64_t> &rows, int64_t m,
                          const std::vector<int64_t> &eq_rows, int64_t me) {
    if (!(aux_in_range(rows, m) && aux_in_range(eq_rows, me))) {
        CORA_FAIL(Error::wrong_value, "the positions must be in [0, " + std::to_string(m) +
                                          ") and [0, " + std::to_string(me) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::select_rows(const std::vector<int64_t> &rows,
                               const std::vector<int64_t> &eq_rows) const {
    // check inputs
    InputChecks checks;

    // 1. the halfspaces
    const Constraints C = constraints();
    // 2. the numbers of rows
    const int64_t m = C.b.size(-1), me = C.be.size(-1);
    // 3. the positions must be rows
    aux_require_in_range(rows, m, eq_rows, me);

    // 4. the inequalities
    auto [A, b] = aux_rows(C.A, C.b, rows);
    // 5. the equalities
    auto [Ae, be] = aux_rows(C.Ae, C.be, eq_rows);
    // 6. a dropped row may be the one that makes the set empty
    const bool all = int64_t(rows.size()) == m && int64_t(eq_rows.size()) == me;
    // 7. the set
    return Polytope(Parts{std::move(A), std::move(b), std::move(Ae), std::move(be), Tensor(),
                          all ? empty_ : EmptyMask()});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
