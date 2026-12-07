// linear_combination - the linear combination of two sets, as CORA's conPolyZono.linComb
//
// The polynomial parts combine as PolyZonotope::linear_combination (the factors of both side by
// side, one new factor t last); the constraints join on blocks and do not read t (CORALean's
// linComb: cartProd, then padVars).
//
// Syntax:
//           S = cPZ.linear_combination(cPZ2);
//
// Inputs:
//           cPZ2 - a constrained polynomial zonotope of the same dimension
//
// Outputs:
//           S - the points (1 - t)/2 x + (1 + t)/2 y
//
// See also: con_poly_zono.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/linComb.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::linear_combination are wrong.
void aux_check_inputs(const ConPolyZono &self, const ConPolyZono &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("linear_combination: the sets differ in dimension"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::linear_combination(const ConPolyZono &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the polynomial parts combined, the constraints of both over one more factor
    return {poly_.linear_combination(S.poly_), cons_.cart_prod(S.cons_).pad_vars(1)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
