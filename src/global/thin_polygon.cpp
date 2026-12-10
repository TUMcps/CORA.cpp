// thin_polygon - a polygon without the vertices that lie close to the line through their neighbors
//
// The vertices are scaled by the resolution and those that Douglas-Peucker needs for a distance of
// 1 are kept; a closed polygon is split at two far apart points into two chains. A polygon of fewer
// than three (open) or four (closed) vertices, and a closed one that would keep fewer than three,
// stays as it is.
//
// Syntax:
//           p = thin_polygon(polygon, resolution);
//           p = thin_polygon(polygon, resolution, closed);
//
// Inputs:
//           polygon - the vertices of one polygon, plane points
//           resolution - the distance, per axis, below which a vertex is dropped
//           closed - whether the polygon is closed; optional, default: true
//
// Outputs:
//           p - the polygon without the dropped vertices
//
// See also: cora/global/geometry.h, union_polygons, plotting::plot

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's plotting thins the polygons it draws

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Douglas-Peucker ---------------------------------------------------------------------------------

// Marks in `keep` the points of idx (indices into pts, the first and last kept) that stay.
void aux_simplify(const std::vector<Point> &pts, const std::vector<std::size_t> &idx,
                  std::vector<bool> &keep) {
    std::vector<std::pair<std::size_t, std::size_t>> stack = {{0, idx.size() - 1}};
    keep[idx.front()] = keep[idx.back()] = true;
    while (!stack.empty()) {
        const auto [lo, hi] = stack.back();
        stack.pop_back();
        // The point farthest from the chord, if it is beyond the tolerance, splits the chain.
        double worst = 1.0; // the tolerance is 1 in the scaled coordinates
        std::size_t at = 0;
        for (std::size_t k = lo + 1; k < hi; ++k) {
            const double dist = segment_distance(pts[idx[k]], pts[idx[lo]], pts[idx[hi]]);
            if (dist > worst) {
                worst = dist;
                at = k;
            }
        }
        if (at == 0) {
            continue;
        }
        keep[idx[at]] = true;
        stack.emplace_back(lo, at);
        stack.emplace_back(at, hi);
    }
}

// The index of the point farthest from the measure `far`, and that distance.
template <class F>
std::pair<std::size_t, double> aux_farthest(std::size_t count, F far) {
    std::size_t best = 0;
    double value = -1;
    for (std::size_t i = 0; i < count; ++i) {
        if (const double v = far(i); v > value) {
            value = v;
            best = i;
        }
    }
    return {best, value};
}

// The points in units of the resolution.
std::vector<Point> aux_scaled(const Outline &polygon, const Point &resolution) {
    std::vector<Point> pts;
    for (const Point &p : polygon) {
        pts.push_back({p[0] / std::max(resolution[0], numerics::kTiny),
                       p[1] / std::max(resolution[1], numerics::kTiny)});
    }
    return pts;
}

/// Which points stay: an open chain is simplified, a loop is split at two far apart points into two
/// chains. Empty if the loop is smaller than the tolerance.
std::vector<bool> aux_kept(const std::vector<Point> &pts, bool closed) {
    const std::size_t n = pts.size();
    std::vector<bool> keep(n, false);
    std::vector<std::size_t> idx(n);
    for (std::size_t i = 0; i < n; ++i) {
        idx[i] = i;
    }
    if (!closed) {
        aux_simplify(pts, idx, keep);
        return keep;
    }
    const auto far = aux_farthest(n, [&](std::size_t i) { return norm(sub(pts[i], pts[0])); });
    if (far.second <= 1.0) {
        return {};
    }
    const std::vector<std::size_t> first(idx.begin(), idx.begin() + far.first + 1);
    std::vector<std::size_t> second(idx.begin() + far.first, idx.end());
    second.push_back(0);
    aux_simplify(pts, first, keep);
    aux_simplify(pts, second, keep);
    return keep;
}

// The points of the polygon that are kept.
Outline aux_select(const Outline &polygon, const std::vector<bool> &keep) {
    Outline out;
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        if (keep[i]) {
            out.push_back(polygon[i]);
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Outline thin_polygon(const Outline &polygon, Point resolution, bool closed) {
    // 1. the number of points
    const std::size_t n = polygon.size();
    // 2. too few points to thin
    if (n < (closed ? 4u : 3u)) {
        return polygon;
    }
    // 3. the points in units of the resolution, so that the limit is 1
    const std::vector<Point> pts = aux_scaled(polygon, resolution);
    // 4. the points that stay
    const std::vector<bool> keep = aux_kept(pts, closed);
    // 5. a loop that is small in all directions stays as it is
    if (keep.empty()) {
        return polygon;
    }
    // 6. the kept points
    const Outline out = aux_select(polygon, keep);
    // 7. a loop of fewer than three points stays as it is
    return closed && out.size() < 3 ? polygon : out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
