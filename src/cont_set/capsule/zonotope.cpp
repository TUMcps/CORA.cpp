// zonotope - a zonotope that contains a capsule
//
// The segment is the zonotope with center c and generator g; the ball adds its interval, n axis
// generators of length r (none for r = 0). The result is larger than the capsule; the capsule is
// enclosed more tightly by a ball covered with 5 n - 1 generators (docs/cora-differences.md).
//
// Syntax:
//           Z = C.zonotope();
//
// Inputs:
//           C - a capsule of dimension n
//
// Outputs:
//           Z - the zonotope with center c and the generators g, r e_1, ..., r e_n (n + 1, n); only
//             g (1, n) for r = 0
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
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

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
