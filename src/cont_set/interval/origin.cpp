// origin - the box {0}, as CORA's interval.origin
//
// Syntax:
//           Interval I = Interval::origin(n);
//
// Inputs:
//           n - dimension, n >= 1
//
// Outputs:
//           I - [0, 0]^n, bounds (n)
//
// See also: unbounded, empty

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Interval Interval::origin(int64_t n) {
    detail::InputChecks checks; // ---
    CORA_CHECK(n >= 1, Error::wrong_value,
               [&] { return "origin: the dimension must be positive, got " + std::to_string(n); });
    // end of input checks ---

    const Tensor zero = Tensor::zeros({n});
    return {zero, zero};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
