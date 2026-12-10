// vertices - the outline of a polygon, exactly
//
// The outer boundary of the union of the pieces (priv_union_outline), counter-clockwise,
// non-convex where the region is; several regions are separated by a NaN row, as
// in Polygon(V), so that Polygon(pgon.vertices()) is the polygon again. A hole is not available
// in a polygon, so the outline has none. The pieces themselves are pieces().
//
// Syntax:
//           V = pgon.vertices();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           V - the outline (p, 2)
//
// See also: pieces, ContSet::vertices, plotting::plot

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_union_outline.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/tensor/tensor.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Polygon::vertices_impl() const {
    // 1. no pieces yet, room for all of them
    std::vector<Tensor> pieces;
    pieces.reserve(pieces_.size());
    // 2. the vertices of each piece
    for (const Polytope &P : pieces_) {
        pieces.push_back(P.vertices());
    }
    // 3. the outline of their union, counter-clockwise
    return priv_union_outline(pieces, like_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
