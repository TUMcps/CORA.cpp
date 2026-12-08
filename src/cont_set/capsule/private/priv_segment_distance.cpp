// priv_segment_distance - the least distance between the axes of two capsules
//
// The problem has two variables, so the minimizer is the stationary point of the squared distance
// if it lies in the box, else on one of the four edges, where one parameter is fixed and the other
// is the clipped minimizer. Every candidate is clipped into the box, so each is a pair of points on
// the segments.
//
// Syntax:
//           Tensor dist = priv_segment_distance(c1, g1, c2, g2);
//
// Inputs:
//           c1 - center of the first segment (..., n, 1)
//           g1 - generator of the first segment (..., n, 1)
//           c2 - center of the second segment (..., n, 1)
//           g2 - generator of the second segment (..., n, 1)
//
// Outputs:
//           dist - (..., 1, 1): min |c1 + g1 x1 - c2 - g2 x2| over x1, x2 in [-1, 1]
//
// See also: priv_axis_distance, Capsule::is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@capsule/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/global/tensor/tensor.h"

#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries of the parameters limited to the box [-1, 1].
Tensor aux_clip(const Tensor &x) { return x.maximum(-1.0).minimum(1.0); }

/// numerator / denominator where the denominator is positive, else 0.
Tensor aux_divide(const Tensor &numerator, const Tensor &denominator) {
    const Tensor positive = denominator.greater(denominator.zeros_like());
    return Tensor::where(
        positive, numerator.divide(Tensor::where(positive, denominator, denominator.ones_like())),
        numerator.zeros_like());
}

/// The terms of the squared distance |d + g1 x1 - g2 x2|^2 of the two segments.
struct Terms {
    Tensor a, b, e, p1, p2;
};

/// The terms a = g1'g1, b = g1'g2, e = g2'g2, p1 = d'g1 and p2 = d'g2 for the offset d of the
/// centers.
Terms aux_terms(const Tensor &d, const Tensor &g1, const Tensor &g2) {
    const auto dot = [](const Tensor &a, const Tensor &b) { return a.multiply(b).sum(-2, true); };
    return {dot(g1, g1), dot(g1, g2), dot(g2, g2), dot(d, g1), dot(d, g2)};
}

/// The parameter pairs (x1, x2) that may minimize the distance: the stationary point, then the
/// edges x1 = -1, x1 = 1, x2 = -1 and x2 = 1 with the other parameter at its minimizer.
std::vector<std::pair<Tensor, Tensor>> aux_candidates(const Terms &t) {
    // the stationary point of |d + g1 x1 - g2 x2|^2: a x1 - b x2 = -p1 and -b x1 + e x2 = p2
    const Tensor det = t.a.multiply(t.e).subtract(t.b.multiply(t.b));
    const Tensor inner1 =
        aux_clip(aux_divide(t.b.multiply(t.p2).subtract(t.e.multiply(t.p1)), det));
    const Tensor inner2 =
        aux_clip(aux_divide(t.a.multiply(t.p2).subtract(t.b.multiply(t.p1)), det));
    // x2 for a given x1 and x1 for a given x2, each the minimizer along its edge
    const auto along2 = [&](const Tensor &x1) {
        return aux_clip(aux_divide(t.p2.add(t.b.multiply(x1)), t.e));
    };
    const auto along1 = [&](const Tensor &x2) {
        return aux_clip(aux_divide(t.b.multiply(x2).subtract(t.p1), t.a));
    };
    const Tensor low = t.a.full_like(t.a.shape(), -1.0), high = t.a.ones_like();
    return {{inner1, inner2},
            {low, along2(low)},
            {high, along2(high)},
            {along1(low), low},
            {along1(high), high}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_segment_distance(const Tensor &c1, const Tensor &g1, const Tensor &c2,
                             const Tensor &g2) {
    // 1. the offset d of the centers
    const Tensor d = c1.subtract(c2);
    // 2. the terms of the squared distance |d + g1 x1 - g2 x2|^2
    const Terms terms = aux_terms(d, g1, g2);
    // 3. the parameters that may minimize it: the stationary point and the four edges of the box
    const auto candidates = aux_candidates(terms);
    // 4. the least distance so far, undefined before the first candidate
    Tensor nearest;
    // 5. the least of |d + g1 x1 - g2 x2| over the candidates
    for (const auto &[x1, x2] : candidates) {
        const Tensor distance = priv_norm(d.add(g1.multiply(x1)).subtract(g2.multiply(x2)));
        nearest = nearest.defined() ? nearest.minimum(distance) : distance;
    }
    // 6. the least distance
    return nearest;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
