// origin - the zonotope bundle {0}, as CORA's zonoBundle.origin
//
// Syntax:
//           ZonoBundle bundle = ZonoBundle::origin(n);
//
// Inputs:
//           n - dimension, n >= 1
//
// Outputs:
//           bundle - one member without generators, centered at 0
//
// See also: from, empty

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonoBundle/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ZonoBundle ZonoBundle::origin(int64_t n) {
    detail::InputChecks checks; // ---
    CORA_CHECK(n >= 1, Error::wrong_value,
               [&] { return "origin: the dimension must be positive, got " + std::to_string(n); });
    // end of input checks ---

    return ZonoBundle({Zonotope::origin(n)});
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
