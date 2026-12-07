// compact - the compact of PolyLevelSet
//
// Syntax:
//           res = P.compact();
//
// Inputs:
//           -
//
// Outputs:
//           res - a PolyLevelSet
//
// See also: poly_level_set

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of lhs (a polynomial zonotope of center -b) as the system, -(-b) read back as b.
PolyLevelSet aux_of_lhs(const PolyZonotope &L, const Tensor &b, int64_t p) {
    return {L.generators().matrix_transpose(), b, L.exponents(), p};
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::compact() const {
    // 1. the merge of the monomials as the merge of the generators of lhs
    std::vector<int64_t> factors(static_cast<std::size_t>(p_));
    // 2. the factors
    for (int64_t i = 0; i < p_; ++i) {
        factors[std::size_t(i)] = i + 1;
    }
    // 3. the compact system
    return aux_of_lhs(lhs(factors).compact_gens(), b_, p_);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
