// copies - several copies of a constraint system, each on its own factors
//
// The result is the cart_prod of a copies of the system: copy j has its rows, its monomials and the
// j-th block of p factors. Zero copies give the system without rows on no factor. Raises
// Error::wrong_value if a is negative.
//
// Syntax:
//           R = S.copies(a);
//
// Inputs:
//           S - a constraint system on p factors, m rows and q monomials
//           a - the number of copies, an integer >= 0
//
// Outputs:
//           R - the system with a m rows and a q monomials on a p factors
//
// See also: cart_prod

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: an operation on the constraints of conPolyZono (CORA's fields A, b and EC)
// CORALean: ContSet/PolyLevelSet/Float/Operations/Copies.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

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
