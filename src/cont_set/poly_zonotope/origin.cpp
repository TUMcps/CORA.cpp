// origin - the polynomial zonotope {0}
//
// Center 0 and no generators.
//
// Syntax:
//           pZ = PolyZonotope::origin(n);
//
// Inputs:
//           n - the dimension, n >= 1 (Error::wrong_value otherwise)
//
// Outputs:
//           pZ - the set with center 0 (n) and no generators
//
// See also: Zonotope::origin

// Authors:       Claude Opus 5.5
// Written:       22-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polyZonotope/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::origin are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "origin: the dimension must be positive, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS PolyZonotope PolyZonotope::origin(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the origin as zonotope
    return PolyZonotope(Zonotope::origin(n));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
