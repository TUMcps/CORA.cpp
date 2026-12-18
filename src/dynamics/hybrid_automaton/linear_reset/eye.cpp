// eye - the identity reset
//
// The reset x+ = x of n states with m inputs that do not enter: A the identity, B and c zero.
//
// Raises Error::wrong_value if n < 1 or m < 0.
//
// Syntax:
//           reset = LinearReset::eye(n);
//           reset = LinearReset::eye(n, m);
//
// Inputs:
//           n - the number of states
//           m - the number of inputs; optional, default: 1
//
// Outputs:
//           reset - the reset x+ = x
//
// See also: LinearReset, LinearReset::lift

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/eye.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearReset::eye are wrong.
void aux_check_inputs(int64_t n, int64_t m) {
    if (!(n >= 1 && m >= 0)) {
        CORA_FAIL(Error::wrong_value, "eye needs n >= 1 states and m >= 0 inputs, got n = " +
                                          std::to_string(n) + ", m = " + std::to_string(m));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS LinearReset LinearReset::eye(int64_t n, int64_t m) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n, m);
    }

    // 1. A the identity
    const Tensor I = Tensor::eye(n);
    // 2. B zero, none without inputs
    const std::optional<Tensor> B = m > 0 ? std::optional(I.zeros_like({n, m})) : std::nullopt;
    // 3. c zero
    return LinearReset(I, B, I.zeros_like({n}));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
