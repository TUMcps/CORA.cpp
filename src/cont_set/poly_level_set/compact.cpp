// compact - the constraint system with equal monomials merged
//
// Monomials of equal exponents are added into the one of the least index, each coefficient sum
// running from the last to the first monomial (the merge of PolyZonotope::compact_gens on lhs). No
// zero monomial is dropped and the right-hand side stays.
//
// Syntax:
//           R = S.compact();
//
// Inputs:
//           S - a constraint system on p factors
//
// Outputs:
//           R - the same rows with one monomial per distinct exponent column
//
// See also: lhs, PolyZonotope::compact_gens

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: an operation on the constraints of conPolyZono (CORA's fields A, b and EC)
// CORALean: ContSet/PolyLevelSet/Float/Operations/Compact.lean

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
