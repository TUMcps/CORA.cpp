// triangulation - triangles that cover a polygon without overlap
//
// The pieces are made disjoint, then each part is cut into the fan of its first vertex.
//
// Syntax:
//           T = pgon.triangulation();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           T - the triangles as vertex polytopes (3, 2), counter-clockwise
//
// See also: split_into_convex_sets, volume

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/triangulation.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/polygon/private/priv.h"

#include <cstddef>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<Polytope> Polygon::triangulation() const {
    // check inputs
    InputChecks checks;

    // 1. the triangles
    std::vector<Polytope> triangles;
    // 2. of every part
    for (const Piece &part : priv_disjoint(priv_hosts(*this))) {
        for (std::size_t i = 1; i + 1 < part.size(); ++i) {
            triangles.push_back(priv_piece({part[0], part[i], part[i + 1]}, like_));
        }
    }
    // 3. the triangles
    return triangles;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
