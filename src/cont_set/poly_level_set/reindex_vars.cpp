// reindex_vars - the reindex_vars of PolyLevelSet
//
// Syntax:
//           res = P.reindex_vars(f);
//
// Inputs:
//           f - a std::vector<int64_t>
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

/// Raises if the inputs of PolyLevelSet::reindex_vars are wrong.
void aux_check_inputs(const std::vector<int64_t> &f, int64_t p) {
    for (const int64_t k : f) {
        if (!(k >= 0 && k < p)) {
            CORA_FAIL(Error::wrong_value, "reindex_vars: the factor " + std::to_string(k) +
                                              " is not in [0, " + std::to_string(p) + ")");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::reindex_vars(const std::vector<int64_t> &f) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(f, p_);
    }

    // 1. factor k of the new system reads the old factor f[k]
    Exponents R;
    // 2. each monomial
    for (const std::vector<int> &col : R_) {
        std::vector<int> e;
        e.reserve(f.size());
        for (const int64_t k : f) {
            e.push_back(col[std::size_t(k)]);
        }
        R.push_back(std::move(e));
    }
    // 3. the system
    return {A_, b_, std::move(R), int64_t(f.size())};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
