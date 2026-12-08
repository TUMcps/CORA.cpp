// priv_hull_polygon - the convex hull of points in the plane as a polygon
//
// Andrew's monotone chain: sorted points, a stack per chain, collinear points dropped.
//
// Syntax:
//           Outline hull = priv_hull_polygon(V);
//
// Inputs:
//           V - K >= 0 points of the plane (2, K), one per column (the layout of the vertex
//             candidates, not of the points of a set, which are rows)
//
// Outputs:
//           hull - the corners counter-clockwise; a point or a segment for a flat set; none for K =
//             0
//
// See also: priv_vertex_candidates, ConZonotope::vertices

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the convex hull of plane points, which MATLAB's convhull supplies.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/tensor/tensor.h"
#include <algorithm>
#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The twice signed area of the turn o -> a -> b.
double aux_cross(const Point &o, const Point &a, const Point &b) {
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

/// The points left of the chain a, b, ..., kept in order (one pass of the monotone chain).
Outline aux_chain(const std::vector<Point> &points) {
    Outline chain;
    for (const Point &p : points) {
        while (chain.size() >= 2 && aux_cross(chain[chain.size() - 2], chain.back(), p) <= 0.0) {
            chain.pop_back();
        }
        chain.push_back(p);
    }
    return chain;
}

/// The points of V (2, K) as pairs, sorted by x then y, each once.
std::vector<Point> aux_sorted_points(const Tensor &V) {
    const std::vector<double> x = V.data();
    const std::size_t K = x.size() / 2;
    std::vector<Point> points(K);
    for (std::size_t k = 0; k < K; ++k) {
        points[k] = {x[k], x[K + k]};
    }
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    return points;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Outline priv_hull_polygon(const Tensor &V) {
    // 1. the points sorted by x then y, each once
    std::vector<Point> points = aux_sorted_points(V);
    // 2. a point or a segment is its own hull
    if (points.size() <= 2) {
        return points;
    }
    // 3. the lower chain from the left to the right, without its last point
    Outline hull = aux_chain(points);
    hull.pop_back();
    // 4. the upper chain back from the right to the left, without its last point
    std::reverse(points.begin(), points.end());
    Outline upper = aux_chain(points);
    upper.pop_back();
    // 5. the lower chain followed by the upper one: the hull counter-clockwise
    hull.insert(hull.end(), upper.begin(), upper.end());
    return hull;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
