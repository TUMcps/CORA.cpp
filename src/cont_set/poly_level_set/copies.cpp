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
// Last update:   ---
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

namespace cora {


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::copies(int64_t a) const {
    detail::Entry entry;
    CORA_CHECK(a >= 0, Error::wrong_value, [&] {
        return "copies: the number of copies must be nonnegative, got " + std::to_string(a);
    });
    // copy j: its rows, its monomials and its block of factors
    PolyLevelSet out = none(b_, 0);
    for (int64_t j = 0; j < a; ++j) out = out.cart_prod(*this);
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
