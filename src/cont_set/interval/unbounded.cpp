// unbounded - the interval that holds every vector
//
// Syntax:
//           I = Interval::unbounded(n);
//
// Inputs:
//           n - the dimension, n >= 0 (Error::wrong_value otherwise)
//
// Outputs:
//           I - the interval (-Inf, Inf)^n with bounds (n)
//
// See also: origin, empty

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/Inf.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::unbounded are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "unbounded: the dimension must be nonnegative, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Interval Interval::unbounded(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. infinity
    const double kInf = std::numeric_limits<double>::infinity();
    // 2. the whole space
    return {Tensor::from_data(std::vector<double>(n, -kInf), {n}),
            Tensor::from_data(std::vector<double>(n, kInf), {n})};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
