// origin - the zonotope {0}, as CORA's zonotope.origin
//
// Syntax:
//           Zonotope Z = Zonotope::origin(n);
//
// Inputs:
//           n - dimension, n >= 1
//
// Outputs:
//           Z - the zonotope with center 0 (n, 1) and no generators
//
// See also: Interval::origin

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Zonotope Zonotope::origin(int64_t n) {
    detail::InputChecks checks; // ---
    CORA_CHECK(n >= 1, Error::wrong_value,
               [&] { return "origin: the dimension must be positive, got " + std::to_string(n); });
    // end of input checks ---

    return {Tensor::zeros({n}), Tensor::zeros({0, n})};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
