// triu - the upper triangular part of an interval matrix
//
// The entries on and above the K-th diagonal are kept, the others are [0, 0].
//
// Syntax:
//           R = I.triu();
//           R = I.triu(K);
//
// Inputs:
//           I - an interval matrix with bounds (batch..., r, c)
//           K - the diagonal from which on the entries are kept, K >= 0 (Error::wrong_value);
//             optional, default 0
//
// Outputs:
//           R - the interval matrix with bounds (batch..., r, c)
//
// See also: tril, Tensor::triu

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@interval/triu.m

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

/// Raises if the inputs of Interval::triu are wrong.
void aux_check_inputs(int64_t K) {
    if (!(K >= 0)) {
        CORA_FAIL(Error::wrong_value, "triu: K must be nonnegative, got " + std::to_string(K));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::triu(int64_t K) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(K);
    }

    // 1. the upper triangle
    return from_matrix_bounds(inf_matrix().triu(K), sup_matrix().triu(K));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
