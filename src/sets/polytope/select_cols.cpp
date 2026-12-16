// select_cols - the polytope in some of its coordinates
//
// Column cols[l] of every row becomes column l, the other columns go, the offsets stay. For cols
// that hold each position once this is the section of the set at 0 in the other coordinates; a
// position may also repeat (the coordinates are then tied). A polytope in vertex form is converted
// to halfspaces first (not a batch). The empty-set flag is kept.
//
// Syntax:
//           Pres = P.select_cols(cols);
//
// Inputs:
//           P - polytope of dimension n
//           cols - positions in [0, n), 0-based
//
// Outputs:
//           Pres - {y in R^|cols| | x in P for x_cols[l] = y_l and the other x_j = 0}
//
// See also: select_rows, lift, Polytope::project

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the factor rows of a constrained zonotope
// CORA.cpp: coracpp/polytope/factor_rows
// CORALean: ContSet/HPolytope/Float/Operations/SelectCols.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/polytope/polytope.h"
#include "global/blocks.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::select_cols are wrong.
void aux_check_inputs(const Polytope &self, const std::vector<int64_t> &cols) {
    const int64_t n = self.dim();
    if (!(std::all_of(cols.begin(), cols.end(), [n](int64_t j) { return j >= 0 && j < n; }))) {
        CORA_FAIL(Error::wrong_value, "the positions must be in [0, " + std::to_string(n) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::select_cols(const std::vector<int64_t> &cols) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, cols);
    }

    // 1. the halfspaces
    const Constraints C = constraints();
    // 2. the selected columns
    return Polytope(
        Parts{select_columns(C.A, cols), C.b, select_columns(C.Ae, cols), C.be, Tensor(), empty_});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
