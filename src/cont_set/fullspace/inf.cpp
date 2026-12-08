// inf - the whole space of n dimensions
//
// Raises Error::wrong_value if n is negative.
//
// Syntax:
//           F = Fullspace::inf(n);
//
// Inputs:
//           n - the dimension, an integer >= 0
//
// Outputs:
//           F - R^n
//
// See also: Interval::unbounded, enclose_points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/Inf.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::inf are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "inf: the dimension must be nonnegative, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::inf(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the whole space
    return Fullspace(n);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
