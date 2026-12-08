// convex_hull - a polynomial zonotope that contains the convex hull, as CORA's convHull_
//
// With no second set CORA returns linComb(pZ, pZ), the segments between two points of the set (no
// convex hull in general, docs/cora-differences.md); so does this. With a second set the
// dependent parts are paired with themselves by linear_combination, those chord sets with each
// other, and the independent generators are those of the combination of the two zero-centered
// zonotopes of the independent blocks, as CORALean's convHull: the pairing, then the column of the
// half-difference of their centers, which is zero.
//
// Syntax:
//           S = pZ.convex_hull();
//           S = pZ.convex_hull(S2);
//           S = pZ.convex_hull(Z);
//           S = pZ.convex_hull(I);
//
// Inputs:
//           S2 - polynomial zonotope, zonotope or box of the dimension of pZ
//           Z - a zonotope
//           I - a box (an interval)
//
// Outputs:
//           S - a polynomial zonotope that contains both sets
//
// See also: linear_combination, enclose

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::convex_hull are wrong.
void aux_check_inputs(const PolyZonotope &self, const PolyZonotope &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "convex_hull: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::convex_hull() const {
    // check inputs
    InputChecks checks;

    // 1. via the linear combination
    return linear_combination(*this);
}

PolyZonotope PolyZonotope::convex_hull(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the chords of the dependent parts with themselves, then with each other
    const PolyZonotope hull =
        no_indep()
            .linear_combination(no_indep())
            .linear_combination(S.no_indep().linear_combination(S.no_indep()));
    // 2. the independent generators: the pairing of the two blocks and the (zero) center column
    const Tensor pairs = priv_pair_independent(GI_, S.GI_);
    // 3. independent generators
    const Tensor GI = Tensor::concat({pairs, c_.zeros_like({1, dim()})}, -2);
    // 4. the hull
    return {hull.center(), hull.generators(), GI, hull.exponents(), hull.ids(), detail::Verbatim{}};
}

PolyZonotope PolyZonotope::convex_hull(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;

    // 1. via polynomial zonotope
    return convex_hull(PolyZonotope(Z));
}

PolyZonotope PolyZonotope::convex_hull(const Interval &I) const {
    // check inputs
    InputChecks checks;

    // 1. via polynomial zonotope
    return convex_hull(PolyZonotope(I));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
