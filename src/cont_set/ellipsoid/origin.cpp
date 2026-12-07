// origin - the ellipsoid that is the origin, as CORA's ellipsoid.origin
//
// The point ellipsoid with Q = 0 and q = 0 in n dimensions.
//
// Syntax:
//           E = Ellipsoid::origin(n);
//
// Inputs:
//           n - the dimension, at least 1
//
// Outputs:
//           E - the origin as an ellipsoid
//
// See also: empty, Capsule::origin

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@ellipsoid/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::origin are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "origin: the dimension must be a positive integer, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Ellipsoid Ellipsoid::origin(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the origin
    return {Tensor::zeros({n}), Tensor::zeros({n, n})};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
