// enclose - a constrained polynomial zonotope that contains the segments between two sets
//
// The two sets must share their factors, exponents and constraints (they differ in the center and
// the generators only). The polynomial parts are enclosed as PolyZonotope::enclose does, which
// adds a factor t last; the constraints do not read t. With a matrix M and a zonotope Z (or an
// interval), the second set is M cPZ + Z.
//
// Syntax:
//           S = cPZ.enclose(cPZ2);
//           S = cPZ.enclose(M, Z);
//           S = cPZ.enclose(M, I);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           cPZ2 - a constrained polynomial zonotope of dimension n with the same factors,
//             exponents and constraints (Error::wrong_value otherwise)
//           M - a matrix (n, n)
//           Z - a zonotope of dimension n
//           I - an interval of dimension n
//
// Outputs:
//           S - a set that contains the segments between the points of the sets with the same
//             factor values
//
// Guarantee: outer
//
// See also: convex_hull, linear_combination

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <string>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::enclose are wrong.
void aux_check_inputs(const ConPolyZono &self, const ConPolyZono &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, std::string("the sets differ in dimension"));
    }
    const bool same = self.ids() == S.ids() && self.exponents() == S.exponents() &&
                      self.constraints().exponents() == S.constraints().exponents() &&
                      self.A().data() == S.A().data() && self.b().data() == S.b().data();
    if (!same) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the sets must have the same factors, exponents and constraints"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::enclose(const ConPolyZono &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the polynomial parts enclosed: one factor more
    const PolyZonotope body = poly_.enclose(S.poly_);
    // 2. the constraints do not read the new factor
    return {body, cons_.pad_vars(1)};
}

ConPolyZono ConPolyZono::enclose(const Tensor &M, const Zonotope &Z) const {
    // check inputs
    InputChecks checks;

    // 1. the second set
    const ConPolyZono other = linear_map(M).plus(Z);
    // 2. the enclosure of the pair
    return enclose(other);
}

ConPolyZono ConPolyZono::enclose(const Tensor &M, const Interval &I) const {
    // check inputs
    InputChecks checks;

    // 1. the interval as a zonotope, then the enclosure
    return enclose(M, priv_box_zonotope(I));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
