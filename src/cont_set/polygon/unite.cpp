// unite - the union of two polygons
//
// The pieces of both polygons; nothing is computed.
//
// Syntax:
//           U = pgon.unite(S);
//
// Inputs:
//           pgon - a polygon
//           S - a polygon
//
// Outputs:
//           U - the polygon of the pieces of both
//
// See also: intersect, set_difference

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/settings.h"

#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polygon Polygon::unite(const Polygon &S) const {
    // check inputs
    InputChecks checks;

    // 1. the pieces of both
    std::vector<Polytope> pieces = pieces_;
    // 2. the pieces of the other
    pieces.insert(pieces.end(), S.pieces_.begin(), S.pieces_.end());
    // 3. the polygon
    return priv_polygon(std::move(pieces), like_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
