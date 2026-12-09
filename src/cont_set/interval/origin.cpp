// origin - the interval that holds only the origin
//
// Syntax:
//           I = Interval::origin(n);
//
// Inputs:
//           n - the dimension, n >= 1 (Error::wrong_value otherwise)
//
// Outputs:
//           I - the interval [0, 0]^n with bounds (n)
//
// See also: unbounded, empty

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::origin are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "origin: the dimension must be positive, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Interval Interval::origin(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. zero
    const Tensor zero = Tensor::zeros({n});
    // 2. the interval at the origin
    return {zero, zero};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
