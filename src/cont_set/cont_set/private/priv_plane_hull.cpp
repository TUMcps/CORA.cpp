// priv_plane_hull - the convex hull of points of the plane as vertex rows
//
// The rows of all tensors are gathered (NaN rows, the empty members, skipped) and reduced to their
// convex hull by planar_hull: counter-clockwise from the least point by x, then y, each vertex
// once, collinear points dropped. No point gives p = 0.
//
// Syntax:
//           Tensor V = priv_plane_hull(points, like);
//
// Inputs:
//           points - tensors of points (..., 2), one per row
//           like - a tensor (batch..., n) of the set's backend
//
// Outputs:
//           V - the vertices (p, 2) of the hull of all points, counter-clockwise
//
// See also: planar_hull, ContSet::vertices

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the polygon around a curved planar set is the hull of the vertices of its pieces

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_plane_hull.h"
#include "cora/global/geometry.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of all tensors as points of the plane, without NaN rows.
std::vector<Point> aux_points(const std::vector<Tensor> &points) {
    std::vector<Point> out;
    for (const Tensor &P : points) {
        const std::vector<double> v = P.data();
        for (std::size_t k = 0; k + 1 < v.size(); k += 2) {
            if (!std::isnan(v[k]) && !std::isnan(v[k + 1])) {
                out.push_back({v[k], v[k + 1]});
            }
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_plane_hull(const std::vector<Tensor> &points, const Tensor &like) {
    // 1. the hull of all points, counter-clockwise
    const Outline hull = planar_hull(aux_points(points));
    // 2. no rows yet
    std::vector<double> rows;
    // 3. its vertices as rows
    for (const Point &p : hull) {
        rows.insert(rows.end(), p.begin(), p.end());
    }
    // 4. a tensor (p, 2) like the set's
    return Tensor::like(like, rows, {static_cast<int64_t>(hull.size()), 2});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
