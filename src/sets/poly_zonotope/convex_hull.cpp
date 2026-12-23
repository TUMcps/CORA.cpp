// convex_hull - a polynomial zonotope that contains the convex hull of one or two sets
//
// The hull is exact for sets without independent generators: it is the segments between two points,
// taken again and again until they hold every combination of dim + 1 points of one set
// (Caratheodory), or of dim points of each of two sets and then between these. CORA takes the
// segments once, which is not convex for a curve in three dimensions (CORALean
// PolyZonotope.convHull_cora_counterexample). Each round multiplies the number of generators by
// about four, so the result grows with the dimension. Independent generators are enclosed: with a
// second set the pairings (half sums, half differences) of the two independent blocks and one zero
// generator. A zonotope or an interval is converted to a polynomial zonotope first.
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
// Guarantee: outer
//
// See also: linear_combination, enclose

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::convex_hull are wrong.
void aux_check_inputs(const PolyZonotope &self, const PolyZonotope &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

/// The segments between two points, taken until the result holds every convex combination of
/// `points` points of S: one round holds 2 of them, each further round twice as many.
PolyZonotope aux_combinations(PolyZonotope S, int64_t points) {
    for (int64_t held = 1; held < points; held *= 2) {
        S = S.linear_combination(S);
    }
    return S;
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::convex_hull() const {
    // check inputs
    InputChecks checks;

    // 1. a point of the hull is a combination of dim + 1 points of the set (Caratheodory)
    return aux_combinations(*this, dim() + 1);
}

PolyZonotope PolyZonotope::convex_hull(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. segments between combinations of at most dim dependent points of each set
    const PolyZonotope hull =
        aux_combinations(no_indep(), std::max<int64_t>(dim(), 2))
            .linear_combination(aux_combinations(S.no_indep(), std::max<int64_t>(dim(), 2)));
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
