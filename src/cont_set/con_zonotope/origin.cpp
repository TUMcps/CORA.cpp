// origin - the constrained zonotope {0}, as CORA's conZonotope.origin
//
// Syntax:
//           ConZonotope cz = ConZonotope::origin(n);
//
// Inputs:
//           n - dimension, n >= 1
//
// Outputs:
//           cz - the center 0 (n, 1), no generators and no constraints
//
// See also: empty, Zonotope::origin

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@conZonotope/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ConZonotope ConZonotope::origin(int64_t n) {
    detail::InputChecks checks; // ---
    CORA_CHECK(n >= 1, Error::wrong_value,
               [&] { return "origin: the dimension must be positive, got " + std::to_string(n); });
    // end of input checks ---

    return {Tensor::zeros({n}), Tensor::zeros({0, n})};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
