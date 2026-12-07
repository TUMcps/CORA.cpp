// empty - the empty polytope of n dimensions
//
// Syntax:
//           Polytope P = Polytope::empty(n);
//
// Inputs:
//           n - dimension, n >= 0
//
// Outputs:
//           P - the empty polytope, flagged in the empty mask: the row 0 <= -1 (none for n = 0), no
//             vertices (0, n)
//
// See also: inf, Polytope::Polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_mask.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::empty are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "empty: the dimension must be nonnegative, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Polytope Polytope::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. number of rows
    const int64_t rows = std::min<int64_t>(n, 1);
    // 2. the contradiction 0 <= -1
    return Polytope(Parts{Tensor::zeros({rows, n}), Tensor::zeros({rows}) - 1.0,
                          Tensor::zeros({0, n}), Tensor::zeros({0}), Tensor::zeros({0, n}),
                          EmptyMask::all_members()});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
