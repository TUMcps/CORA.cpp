// copies - the copies of PolyLevelSet
//
// Syntax:
//           res = P.copies(a);
//
// Inputs:
//           a - a int64_t
//
// Outputs:
//           res - a PolyLevelSet
//
// See also: poly_level_set

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of PolyLevelSet, split from poly_level_set.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyLevelSet::copies are wrong.
void aux_check_inputs(int64_t a) {
    if (!(a >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "copies: the number of copies must be nonnegative, got " + std::to_string(a));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::copies(int64_t a) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(a);
    }

    // 1. copy j: its rows, its monomials and its block of factors
    PolyLevelSet out = none(b_, 0);
    // 2. each copy
    for (int64_t j = 0; j < a; ++j) {
        out = out.cart_prod(*this);
    }
    // 3. the copies
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
