// pad_right - the polytope with new free coordinates before the old
//
// Every row gets k zero columns on the left and the offsets stay: R^k times the set. A polytope in
// vertex form is converted to halfspaces first (not a batch). The empty-set flag is kept.
//
// Syntax:
//           Pres = P.pad_right(k);
//
// Inputs:
//           P - polytope of dimension n
//           k - the number of new coordinates, k >= 0
//
// Outputs:
//           Pres - {(y, x) | y in R^k, x in P}, in halfspace form
//
// See also: pad_left, stack_rows, Polytope::lift

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the factor rows of a constrained zonotope
// CORALean: ContSet/HPolytope/Float/Operations/PadRight.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/blocks.h"

#include <cstdint>
#include <string>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows M (..., rows, n) with k zero columns before them.
Tensor aux_padded(const Tensor &M, int64_t k) {
    return Tensor::concat({zeros_block(M, M.shape()[M.ndim() - 2], k), M}, -1);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::pad_right are wrong.
void aux_check_inputs(int64_t k) {
    if (!(k >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "pad_right: the number of new coordinates must be nonnegative, got " +
                      std::to_string(k));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::pad_right(int64_t k) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(k);
    }

    // 1. the halfspaces
    const Constraints C = constraints();
    // 2. padded
    return Polytope(Parts{aux_padded(C.A, k), C.b, aux_padded(C.Ae, k), C.be, Tensor(), empty_});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
