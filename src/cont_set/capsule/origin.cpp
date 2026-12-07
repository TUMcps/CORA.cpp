// origin - the capsule that is the origin
//
// Syntax:
//           C = Capsule::origin(n);
//
// Inputs:
//           n - the dimension, an integer >= 1
//
// Outputs:
//           C - the capsule with center 0, generator 0 and radius 0 in R^n
//
// See also: empty

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::origin are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "origin: the dimension must be a positive integer, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Capsule Capsule::origin(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the point at the origin
    return {Tensor::zeros({n}), Tensor::zeros({n}), 0.0};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
