// convex_hull - a polynomial zonotope that contains the convex hull of one or two sets
//
// Without a second set the result is the set of the points (1 - t)/2 x + (1 + t)/2 y, x and y in
// the set, t in [-1, 1]: the segments between two points of the set, which is no convex hull of a
// nonconvex set (docs/cora-differences.md). With a second set the dependent parts of both are
// combined as such chords of themselves and then with each other (linear_combination). The
// independent generators are the pairings (half sums, half differences) of the two independent
// blocks and one zero generator. A zonotope or an interval is converted to a polynomial zonotope
// first.
//
// Syntax:
//           hull = pZ.convex_hull();
//           hull = pZ.convex_hull(S);
//           hull = pZ.convex_hull(Z);
//           hull = pZ.convex_hull(I);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           S - a polynomial zonotope of dimension n
//           Z - a zonotope of dimension n, not a batch
//           I - an interval of dimension n
//
// Outputs:
//           hull - a polynomial zonotope that contains both sets; Error::dimension_mismatch if the
//             dimensions differ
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
