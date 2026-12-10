// planar_hull - the convex hull of points of the plane, counter-clockwise
//
// Andrew's monotone chain: the points sorted by x, then y, each once; the lower chain from the
// left to the right and the upper chain back, each without the points that do not turn left
// (collinear points are dropped). One or two distinct points are their own hull.
//
// Syntax:
//           Outline h = planar_hull(points);
//
// Inputs:
//           points - points of the plane, in any order, repeats allowed
//
// Outputs:
//           h - the vertices of the hull, counter-clockwise from the least point by x, then y
//
// See also: cora/global/geometry.h, ConZonotope::vertices, plotting::hull_faces

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA calls MATLAB's convhull

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"

#include <algorithm>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The twice signed area of the turn o -> a -> b.
double aux_turn(const Point &o, const Point &a, const Point &b) {
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

/// The points left of the chain a, b, ..., kept in order, without the last (one monotone chain).
Outline aux_chain(const std::vector<Point> &points) {
    Outline chain;
    for (const Point &p : points) {
        while (chain.size() >= 2 && aux_turn(chain[chain.size() - 2], chain.back(), p) <= 0.0) {
            chain.pop_back();
        }
        chain.push_back(p);
    }
    chain.pop_back();
    return chain;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Outline planar_hull(std::vector<Point> points) {
    // 1. the points sorted by x then y, each once
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    // 2. a point or a segment is its own hull
    if (points.size() <= 2) {
        return points;
    }
    // 3. the lower chain from the left to the right, without its last point
    Outline hull = aux_chain(points);
    // 4. the upper chain back from the right to the left, without its last point
    std::reverse(points.begin(), points.end());
    const Outline upper = aux_chain(points);
    // 5. the lower chain followed by the upper one: the hull counter-clockwise
    hull.insert(hull.end(), upper.begin(), upper.end());
    return hull;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
