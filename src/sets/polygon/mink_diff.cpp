// mink_diff - the Minkowski difference of two polygons
//
// The points x with x + S inside the polygon. For each convex piece Q of S, centered at its
// center c, the difference is the polygon shifted by -c without what -(Q - c) sweeps along the
// boundary of the shifted polygon (the convex hull of its two positions on each edge); the
// differences of the pieces are intersected. CORA sweeps S as a whole, which is exact for a
// convex S only (docs/cora-differences.md).
//
// Syntax:
//           Polygon R = pgon.mink_diff(S);
//           Polygon R = pgon.mink_diff(p);
//
// Inputs:
//           pgon - a polygon
//           S - a polygon (or a set that becomes one), with at least one piece
//           p - a point (2), which shifts the polygon by -p
//
// Outputs:
//           R - the difference, maybe empty
//
// Guarantee: exact
//
// See also: plus, set_difference

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "sets/polygon/private/priv.h"

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// What the vertices Q (k, 2) cover while they move along every edge of the boundary of P.
Polygon aux_sweep(const Polygon &P, const Tensor &Q) {
    std::vector<Polytope> pieces;
    for (const Ring &ring : priv_rings(P.vertices().data())) {
        for (std::size_t i = 0; i < ring.size(); ++i) {
            const auto &a = ring[i], &b = ring[(i + 1) % ring.size()];
            const Tensor from = Q + Tensor::like(Q, {a[0], a[1]}, {2});
            const Tensor to = Q + Tensor::like(Q, {b[0], b[1]}, {2});
            pieces.emplace_back(Tensor::concat({from, to}, 0));
        }
    }
    return priv_polygon(std::move(pieces), P.like());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the subtrahend has no piece.
void aux_check_inputs(const Polygon &S) {
    if (!(S.num_pieces() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the subtrahend must not be empty"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polygon Polygon::mink_diff(const Polygon &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S);
    }

    // 1. the difference by every convex piece of S, intersected
    std::optional<Polygon> result;
    // 2. piece by piece
    for (const Polytope &piece : S.pieces_) {
        // 2.a the piece about its center, and the polygon moved by that center
        const Tensor &V = piece.V();
        const Tensor c = V.mean(0);
        const Polygon P = plus(-c);
        // 2.b without what the reflected piece sweeps along the boundary
        const Polygon D = P.set_difference(aux_sweep(P, c - V));
        result = result ? result->intersect(D) : D;
    }
    // 3. the intersection of all
    return *result;
}

Polygon Polygon::mink_diff(const Tensor &p) const {
    // check inputs
    InputChecks checks;

    // 1. a point shifts
    return plus(-p);
}

Set Polygon::mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const {
    // check inputs
    InputChecks checks;

    // 1. CORA has one method
    if (method && *method != "exact") {
        CORA_FAIL(Error::wrong_value, "the method of a polygon is 'exact', got '" + *method + "'");
    }
    // 2. the class checks the rest
    checks.hand_over();
    // 3. the subtrahend as a polygon
    return mink_diff(Polygon(S2));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
