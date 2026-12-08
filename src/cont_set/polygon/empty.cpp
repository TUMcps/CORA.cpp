// empty - the empty polygon
//
// The polygon without a piece. A polygon is two-dimensional, so n must be 2 (Error::wrong_value
// otherwise).
//
// Syntax:
//           pgon = Polygon::empty();
//           pgon = Polygon::empty(n);
//
// Inputs:
//           n - the dimension, 2 (optional, default 2)
//
// Outputs:
//           pgon - the polygon without a piece
//
// See also: polygon, representsa

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polygon/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::empty are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n == 2)) {
        CORA_FAIL(Error::wrong_value,
                  "empty: a polygon is two-dimensional, got n = " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polygon Polygon::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. no piece
    return Polygon(std::vector<Polytope>{});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
