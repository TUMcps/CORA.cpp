// pad_vars - the constraint system on more factors
//
// The r new factors come after the old ones and occur in no monomial. Raises Error::wrong_value if
// r is negative.
//
// Syntax:
//           R = S.pad_vars(r);
//
// Inputs:
//           S - a constraint system on p factors
//           r - the number of new factors, an integer >= 0
//
// Outputs:
//           R - the same rows on p + r factors
//
// See also: reindex_vars, cart_prod

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: an operation on the constraints of conPolyZono (CORA's fields A, b and EC)
// CORALean: ContSet/PolyLevelSet/Float/Operations/PadVars.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyLevelSet::pad_vars are wrong.
void aux_check_inputs(int64_t r) {
    if (!(r >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "pad_vars: the number of new factors must be nonnegative, got " +
                      std::to_string(r));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::pad_vars(int64_t r) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(r);
    }

    // 1. the new factors read by no monomial
    Exponents R = R_;
    // 2. padded monomials
    for (std::vector<int> &col : R) {
        col.resize(std::size_t(p_ + r), 0);
    }
    // 3. the system
    return {A_, b_, std::move(R), p_ + r};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
