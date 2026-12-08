// convex_hull - the convex hull of a polygon
//
// The vertex polytope of the vertices of every piece, in their order; a polygon without piece gives
// the empty polytope. The hull is a conservative result: it is a superset of the polygon.
//
// Syntax:
//           P = pgon.convex_hull();
//           P = pgon.polytope();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           P - the convex hull, a vertex polytope (k, 2)
//
// See also: split_into_convex_sets, Polytope::convex_hull

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polygon/convHull_.m
// CORA: contSet/@polygon/polytope.m
// CORALean: ContSet/Polygon/Float/Operations/ConvHullOfList.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/settings.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope Polygon::convex_hull() const {
    // check inputs
    InputChecks checks;

    // 1. no piece
    if (pieces_.empty()) {
        return Polytope(like_);
    }
    // 2. the vertices
    std::vector<Tensor> parts;
    // 3. room
    parts.reserve(pieces_.size());
    // 4. of every piece
    for (const Polytope &P : pieces_) {
        parts.push_back(P.V());
    }
    // 5. the hull
    return Polytope(Tensor::concat(parts, 0));
}

Polytope Polygon::polytope() const { return convex_hull(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
