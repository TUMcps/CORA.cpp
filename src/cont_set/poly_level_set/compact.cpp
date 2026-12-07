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
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of lhs (a polynomial zonotope of center -b) as the system, -(-b) read back as b.
PolyLevelSet aux_of_lhs(const PolyZonotope &L, const Tensor &b, int64_t p) {
    return {L.generators().matrix_transpose(), b, L.exponents(), p};
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::compact() const {
    // 1. the identifiers 1, ..., p of the factors, as lhs numbers them
    const std::vector<int64_t> factors = priv_ids(p_);
    // 2. equal monomials merge as equal generators of lhs do
    return aux_of_lhs(lhs(factors).compact_gens(), b_, p_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
