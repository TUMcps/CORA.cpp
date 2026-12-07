// tril - the lower triangular part of an interval matrix, as CORA's interval.tril
//
// Syntax:
//           Interval R = I.tril();
//           Interval R = I.tril(K);
//
// Inputs:
//           K - the diagonal from which on the entries are kept, K >= 0 (default 0)
//
// Outputs:
//           R - the entries on and below the K-th diagonal, [0, 0] above it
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
    return from_matrix(inf_matrix().tril(K), sup_matrix().tril(K));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
