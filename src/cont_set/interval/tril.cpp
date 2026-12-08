// tril - the lower triangular part of an interval matrix
//
// The entries on and below the K-th diagonal are kept, the others are [0, 0].
//
// Syntax:
//           R = I.tril();
//           R = I.tril(K);
//
// Inputs:
//           I - an interval matrix with bounds (batch..., r, c)
//           K - the entries above this diagonal are dropped, K >= 0 (Error::wrong_value); optional,
//             default 0
//
// Outputs:
//           R - the interval matrix with bounds (batch..., r, c)
//
// See also: triu, Tensor::tril

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@interval/tril.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::tril are wrong.
void aux_check_inputs(int64_t K) {
    if (!(K >= 0)) {
        CORA_FAIL(Error::wrong_value, "tril: K must be nonnegative, got " + std::to_string(K));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::tril(int64_t K) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(K);
    }

    // 1. the lower triangle
    return from_matrix_bounds(inf_matrix().tril(K), sup_matrix().tril(K));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
