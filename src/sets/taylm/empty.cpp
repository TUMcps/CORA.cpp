// empty - the empty Taylor models of n coordinates
//
// One model per coordinate in n variables, without terms, with the remainder [1, 0], which holds no
// number.
//
// Syntax:
//           std::vector<Taylm> T = Taylm::empty(n);
//
// Inputs:
//           n - the dimension, at least 1
//
// Outputs:
//           T - n models
//
// See also: representsa

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@taylm/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if n is no dimension.
void aux_check_inputs(int64_t n) {
    if (n < 1) {
        CORA_FAIL(Error::wrong_value, "n must be at least 1, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the constant 0 with the remainder [1, 0]
    return std::vector<Taylm>(std::size_t(n), constant(0.0, n).widened({1.0, 0.0}));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
