// vertices - the vertices of a polygon, exactly
//
// The extreme vertices of every piece (counter-clockwise from the least by y, then x), the pieces
// in their order, each vertex listed once. A polygon cut from a boundary has the corners of the
// boundary; after a Boolean operation a vertex where pieces meet may lie inside the region. Their
// convex hull is that of the polygon; the pieces themselves are pieces().
//
// Syntax:
//           V = pgon.vertices();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           V - the vertices (p, 2)
//
// See also: pieces, ContSet::vertices, plotting::plot

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/geometry.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The extreme vertices of the pieces, in their order, each once.
std::vector<Point> aux_corners(const Polygon &pgon) {
    std::vector<Point> corners;
    for (const Piece &p : priv_hosts(pgon)) {
        for (const Point &x : priv_hull(p)) {
            if (std::find(corners.begin(), corners.end(), x) == corners.end()) {
                corners.push_back(x);
            }
        }
    }
    return corners;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Polygon::vertices_impl() const {
    // 1. the corners of the pieces
    const std::vector<Point> corners = aux_corners(*this);
    // 2. no rows yet
    std::vector<double> rows;
    // 3. the corners as rows
    for (const Point &x : corners) {
        rows.insert(rows.end(), x.begin(), x.end());
    }
    // 4. a tensor (p, 2) of the pieces' backend
    return Tensor::like(like_, rows, {static_cast<int64_t>(corners.size()), 2});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
