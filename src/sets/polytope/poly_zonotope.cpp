// poly_zonotope - the polynomial zonotope of a bounded polytope
//
// Every vertex is a set without factors; the hulls of neighbouring sets are formed level by level
// (PolyZonotope::linear_combination, one new factor per hull) until one set is left, an odd last
// set staying for the next level. The result is the convex hull of the vertices. A vertex form
// gives its extreme vertices in their order, a halfspace form those of Polytope::vertices, which
// are computed and so carry their roundoff. CORA pairs nearest neighbours and has a second
// construction in the plane; the set is the same. k vertices give one factor per hull and a number
// of generators that grows like k^2. The empty polytope is Error::empty_set. Not a batch.
//
// Syntax:
//           PolyZonotope pZ = P.poly_zonotope();
//
// Inputs:
//           P - a bounded polytope of dimension n, not a batch
//
// Outputs:
//           pZ - the same set
//
// Guarantee: exact
//
// See also: vertices, PolyZonotope::linear_combination

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polytope/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of Polytope::poly_zonotope are wrong.
void aux_check_inputs(const Polytope &P) {
    if (P.is_v_rep() && P.V().ndim() != 2) {
        CORA_FAIL(Error::not_supported, "it supports a single polytope, not a batch");
    }
}

/// One set without factors per row of the points (k, n).
std::vector<PolyZonotope> aux_points(const Tensor &points, int64_t n) {
    std::vector<PolyZonotope> sets;
    sets.reserve(std::size_t(points.shape()[0]));
    for (int64_t k = 0; k < points.shape()[0]; ++k) {
        const Tensor v = points.slice(0, k, k + 1).squeeze(0);
        sets.emplace_back(Zonotope(v, v.zeros_like({0, n})));
    }
    return sets;
}

/// The hulls of the sets 1 and 2, 3 and 4, ...; an odd last set stays.
std::vector<PolyZonotope> aux_join_pairs(const std::vector<PolyZonotope> &sets) {
    std::vector<PolyZonotope> out;
    out.reserve((sets.size() + 1) / 2);
    for (std::size_t i = 0; i + 1 < sets.size(); i += 2) {
        out.push_back(sets[i].linear_combination(sets[i + 1]));
    }
    if (sets.size() % 2 == 1) {
        out.push_back(sets.back());
    }
    return out;
}

/// The hull of the points (k, n), k >= 1: one set each, joined level by level.
PolyZonotope aux_hull(const Tensor &points, int64_t n) {
    std::vector<PolyZonotope> sets = aux_points(points, n);
    while (sets.size() > 1) {
        sets = aux_join_pairs(sets);
    }
    return sets.front();
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope Polytope::poly_zonotope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
        priv_check_range({A_, b_, Ae_, be_, V_});
    }

    // 1. the vertices: a vertex form keeps its extreme ones, and with them their gradients
    const Tensor points = is_v_rep() ? compact("V").V() : vertices();
    // 2. the empty set has no polynomial zonotope
    if (points.shape()[0] == 0) {
        CORA_FAIL(Error::empty_set, "the empty set has no polynomial zonotope");
    }
    // 3. one set per vertex, joined level by level with its neighbour
    return aux_hull(points, dim());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
