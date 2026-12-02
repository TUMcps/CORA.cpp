// pad_vars - the pad_vars of PolyLevelSet
//
// Syntax:
//           res = P.pad_vars(r);
//
// Inputs:
//           r - a int64_t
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

PolyLevelSet PolyLevelSet::pad_vars(int64_t r) const {
    detail::Entry entry;
    CORA_CHECK(r >= 0, Error::wrong_value, [&] {
        return "pad_vars: the number of new factors must be nonnegative, got " + std::to_string(r);
    });
    // the new factors read by no monomial
    Exponents R = R_;
    for (std::vector<int> &col : R) col.resize(std::size_t(p_ + r), 0);
    return {A_, b_, std::move(R), p_ + r};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
