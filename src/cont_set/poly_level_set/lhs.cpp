// lhs - the lhs of PolyLevelSet
//
// Syntax:
//           res = P.lhs(ids);
//
// Inputs:
//           ids - a std::vector<int64_t>
//
// Outputs:
//           res - a PolyZonotope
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

PolyZonotope PolyLevelSet::lhs(const std::vector<int64_t> &ids) const {
    // the center -b as 0 - b, so that a zero row stays +0
    return {b_.zeros_like() - b_, A_.matrix_transpose(), A_.zeros_like({0, num_rows()}), R_, ids,
            detail::Verbatim{}};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
