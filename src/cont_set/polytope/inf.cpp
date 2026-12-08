// inf - the polytope R^n of n dimensions
//
// The set has no constraints. The 2^n vertices at infinity are not held.
//
// Syntax:
//           Polytope P = Polytope::inf(n);
//
// Inputs:
//           n - dimension, n >= 0
//
// Outputs:
//           P - the polytope without constraints, which every point satisfies
//
// See also: empty, Polytope::box

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/Inf.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::inf are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "inf: the dimension must be nonnegative, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Polytope Polytope::inf(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. no constraint
    return Polytope(Parts{Tensor::zeros({0, n}), Tensor::zeros({0}), Tensor::zeros({0, n}),
                          Tensor::zeros({0}), Tensor()});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
