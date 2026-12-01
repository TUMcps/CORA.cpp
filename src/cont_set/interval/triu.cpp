// triu - the upper triangular part of an interval matrix, as CORA's interval.triu
//
// Syntax:
//           Interval R = I.triu();   Interval R = I.triu(K);
//
// Inputs:
//           K - the diagonal from which on the entries are kept, K >= 0 (default 0)
//
// Outputs:
//           R - the entries on and above the K-th diagonal, [0, 0] below it
//
// See also: tril, Tensor::triu

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@interval/triu.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Interval::triu(int64_t K) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(K >= 0, Error::wrong_value,
               [&] { return "triu: K must be nonnegative, got " + std::to_string(K); });
    // end of input checks ---

    return from_matrix(inf_matrix().triu(K), sup_matrix().triu(K));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
