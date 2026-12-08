// get_subset - the constraint system after the substitution x_k = cen + rad x_k
//
// Factor k is replaced by cen + rad x_k in every monomial. A monomial with the exponent e in x_k
// becomes the e + 1 monomials of the binomial expansion (cen + rad x_k)^e = sum_j C(e, j) cen^(e-j)
// rad^j x_k^j, one column for each power j of x_k, up to the largest exponent of x_k in S. No
// monomial is merged or dropped. Raises Error::wrong_value if k is not a factor.
//
// Syntax:
//           R = S.get_subset(k, cen, rad);
//
// Inputs:
//           S - a constraint system on p factors
//           k - the factor to substitute, 0-based, 0 <= k < p
//           cen - the center of the new range of factor k
//           rad - the radius of the new range of factor k
//
// Outputs:
//           R - the system on the same p factors with the substituted monomials
//
// See also: compact, lhs

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: an operation on the constraints of conPolyZono (CORA's fields A, b and EC)
// CORALean: ContSet/PolyLevelSet/Float/Operations/GetSubset.lean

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
