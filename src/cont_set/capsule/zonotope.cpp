// zonotope - a zonotope that contains a capsule, as CORA's capsule.zonotope
//
// The segment is the zonotope of c and g; the ball adds its box, n generators of length r. CORA
// encloses the ball tighter, with 5 n - 1 generators of the equal-area partition (docs/cora-
// differences.md); a radius of 0 adds nothing.
//
// Syntax:
//           Z = C.zonotope();
//
// Inputs:
//           -
//
// Outputs:
//           Z - the zonotope of c, g and r times the identity
//
// See also: ellipsoid, interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::zonotope are wrong.
void aux_check_inputs(const Capsule &self) {
    if (!(!self.is_empty())) {
        CORA_FAIL(Error::empty_set, std::string("zonotope: the capsule is empty"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Capsule::zonotope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. without radius: the generator row (a symmetric matrix, its rows are its columns)
    if (priv_all(rc().equal(rc().zeros_like()))) {
        return Zonotope(c_, g_.expand_dims(-2));
    }
    // 2. the generator row, then r times the axes
    return Zonotope(c_,
                    Tensor::concat({g_.expand_dims(-2), rc().multiply(c_.eye_like(dim()))}, -2));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
