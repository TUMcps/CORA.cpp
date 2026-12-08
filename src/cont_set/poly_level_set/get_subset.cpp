// get_subset - the get_subset of PolyLevelSet
//
// Syntax:
//           res = P.get_subset(k, cen, rad);
//
// Inputs:
//           k - a int64_t
//           cen - a double
//           rad - a double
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
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyLevelSet::get_subset are wrong.
void aux_check_inputs(int64_t k, int64_t p) {
    if (!(k >= 0 && k < p)) {
        CORA_FAIL(Error::wrong_value, "get_subset: the factor " + std::to_string(k) +
                                          " is not in [0, " + std::to_string(p) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::get_subset(int64_t k, double cen, double rad) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(k, p_);
    }

    // 1. the subset of the monomials
    ExpandedColumns x = priv_get_subset_expand(A_.matrix_transpose(), R_, std::size_t(k), cen, rad);
    // 2. the system
    return {x.G.matrix_transpose(), b_, std::move(x.E), p_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
