// get_holes - the holes of a polygon
//
// A polygon is a list of convex pieces whose union is the region; a hole is an inner ring of the
// boundary of that union: the clockwise loops of the exact union of the pieces (union_polygons).
// Every hole is returned as a polygon of its own; an island inside a hole is part of the polygon
// and not of the hole's polygon.
//
// Syntax:
//           std::vector<Polygon> holes = pgon.get_holes();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           holes - one polygon per hole, none for a polygon without holes
//
// Guarantee: exact
//
// See also: Polygon::vertices, set_difference

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/getHoles.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "sets/polygon/private/priv.h"

#include <cstdint>
#include <ranges>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of an inner loop of the union, counter-clockwise, as the rows of a tensor.
Tensor aux_rows(const Outline &loop, const Tensor &like) {
    std::vector<double> rows;
    for (auto p : std::ranges::reverse_view(loop)) {
        rows.insert(rows.end(), p.begin(), p.end());
    }
    return Tensor::like(like, rows, {static_cast<int64_t>(loop.size()), 2});
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Polygon> Polygon::get_holes() const {
    // check inputs
    InputChecks checks;

    // 1. the convex hull of every piece with an area
    std::vector<Outline> hulls;
    // 2. piece by piece
    for (const Piece &piece : priv_hosts(*this)) {
        Outline hull = planar_hull(piece);
        if (hull.size() >= 3) {
            hulls.push_back(hull);
        }
    }
    // 3. the inner loops of their exact union run clockwise, each is a hole
    std::vector<Polygon> holes;
    // 4. those loops
    for (const Outline &loop : union_polygons(hulls, 0.0)) {
        if (area(loop) < 0) {
            holes.emplace_back(aux_rows(loop, like_));
        }
    }
    // 5. the holes
    return holes;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
