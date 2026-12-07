// vertices - the outlines of a polygon, as CORA's vertices_
//
// One counter-clockwise loop per piece, the extreme vertices of the piece (what plot unites);
// the vertices as stored are pieces(). CORA returns the polyshape boundary. A polygon is
// two-dimensional, so vertices_3d is refused.
//
// Syntax:
//           std::vector<Outline> loops = pgon.vertices();
//
// Inputs:
//           -
//
// Outputs:
//           loops - the outline of every piece
//
// See also: pieces, plot

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/error.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<Outline> Polygon::vertices_impl() const {
    // 1. the outlines
    std::vector<Outline> out;
    // 2. of the pieces
    for (const Piece &p : priv_hosts(*this)) {
        const Piece hull = priv_hull(p);
        if (!hull.empty()) {
            out.emplace_back(hull.begin(), hull.end());
        }
    }
    // 3. the outlines
    return out;
}

std::vector<std::vector<Point3>> Polygon::vertices_3d_impl() const {
    // 1. not supported
    CORA_FAIL(Error::not_supported, "vertices_3d: a polygon is two-dimensional, use vertices");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
