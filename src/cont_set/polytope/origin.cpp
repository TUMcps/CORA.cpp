// origin - the polytope {0}
//
// The polytope holds both forms: the equalities x = 0 and the vertex 0. The same set as the simplex
// x >= 0, sum x <= 0, in the form of equalities.
//
// Syntax:
//           Polytope P = Polytope::origin(n);
//
// Inputs:
//           n - dimension, n >= 1
//
// Outputs:
//           P - {0} in R^n
//
// See also: Polytope::empty, Polytope::inf

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/origin.m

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

/// Raises if the inputs of Polytope::origin are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "origin: the dimension must be a positive integer, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Polytope Polytope::origin(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the equalities x = 0
    return Polytope(Parts{Tensor::zeros({0, n}), Tensor::zeros({0}), Tensor::eye(n),
                          Tensor::zeros({n}), Tensor::zeros({1, n})});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
