// lhs - the polynomial of the rows as a polynomial zonotope
//
//           A mu_R(x) - b
//
// The polynomial zonotope has m dimensions, the center -b, one dependent generator for each
// monomial (a column of A) with the exponents R, and no independent generator; nothing is merged.
// Raises Error::wrong_value unless ids has one distinct identifier per factor.
//
// Syntax:
//           Z = S.lhs(ids);
//
// Inputs:
//           S - a constraint system on p factors, m rows and q monomials
//           ids - the identifiers of the p factors, distinct
//
// Outputs:
//           Z - the polynomial zonotope of dimension m with q dependent generators
//
// See also: compact, level_set

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: an operation on the constraints of conPolyZono (CORA's fields A, b and EC)
// CORALean: ContSet/PolyLevelSet/Float/Operations/Lhs.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyLevelSet::lhs are wrong.
void aux_check_inputs(const std::vector<int64_t> &ids, int64_t p) {
    if (!(int64_t(ids.size()) == p)) {
        CORA_FAIL(Error::wrong_value, "lhs: one identifier per factor (" + std::to_string(p) +
                                          "), got " + std::to_string(ids.size()));
    }
    if (!(std::set<int64_t>(ids.begin(), ids.end()).size() == ids.size())) {
        CORA_FAIL(Error::wrong_value, std::string("lhs: the identifiers must be distinct"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyLevelSet::lhs(const std::vector<int64_t> &ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(ids, p_);
    }

    // 1. the center -b as 0 - b, so that a zero row stays +0
    return {b_.zeros_like() - b_, A_.matrix_transpose(), A_.zeros_like({0, num_rows()}), R_, ids,
            detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
