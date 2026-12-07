// origin - the constrained zonotope {0}
//
// Syntax:
//           ConZonotope cz = ConZonotope::origin(n);
//
// Inputs:
//           n - dimension, n >= 1
//
// Outputs:
//           cz - the set {0} of dimension n: center 0 (n), no generators and no constraints
//
// See also: empty, Zonotope::origin

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@conZonotope/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::origin are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "origin: the dimension must be positive, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ConZonotope ConZonotope::origin(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the origin
    return {Tensor::zeros({n}), Tensor::zeros({0, n})};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
