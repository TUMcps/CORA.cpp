// hausdorff_distance - the Hausdorff distance of a polygon to a polygon or points
//
// For points both directions: the largest distance of a point to the polygon (0 inside, else the
// least distance to a piece), and of the polygon to the points, taken in the cells of the points in
// each piece. CORA takes the first only (CORALean Polygon.hausdorffDist_counterexample). For two
// polygons the largest distance of a vertex of one to the other, which is exact where the other
// polygon is convex and else a lower bound. An empty polygon has the distance 0 to the empty set
// and Inf to another.
//
// Syntax:
//           d = pgon.hausdorff_distance(S);
//           d = pgon.hausdorff_distance(points);
//
// Inputs:
//           pgon - a polygon
//           S - a polygon
//           points - points (N, 2), one per row
//
// Outputs:
//           d - the Hausdorff distance
//
// See also: Polytope::hausdorff_distance, Polygon::contains

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/hausdorffDist.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Distances ---------------------------------------------------------------------------------------

/// The distance of the point x (2) to the polygon: 0 inside, else the least over the pieces.
double aux_distance_to_point(const Polygon &pgon, const Tensor &x) {
    if (pgon.contains(x).all()) {
        return 0.0;
    }
    double least = std::numeric_limits<double>::infinity();
    for (const Polytope &P : pgon.pieces()) {
        least = std::min(least, P.distance(x).item());
    }
    return least;
}

/// The largest distance of the points (N, 2) to the polygon; a row of NaN only is no point, it
/// separates two regions in a polygon's vertices.
double aux_farthest(const Polygon &pgon, const Tensor &points) {
    double farthest = 0.0;
    for (int64_t i = 0; i < points.size(0); ++i) {
        const Tensor x = points.slice(0, i, i + 1).reshape({2});
        if (x.isnan().min().item() == 0.0) {
            farthest = std::max(farthest, aux_distance_to_point(pgon, x));
        }
    }
    return farthest;
}


// The distance to the points ----------------------------------------------------------------------

/// A point of the plane.
using Point = std::array<double, 2>;

/// The corners of a convex piece in the order of their angle about their mean.
std::vector<Point> aux_corners(const Polytope &piece) {
    const std::vector<double> v = piece.vertices().data();
    std::vector<Point> corners;
    Point mean{0.0, 0.0};
    for (std::size_t i = 0; i + 1 < v.size(); i += 2) {
        corners.push_back({v[i], v[i + 1]});
        mean = {mean[0] + v[i], mean[1] + v[i + 1]};
    }
    mean = {mean[0] / double(corners.size()), mean[1] / double(corners.size())};
    std::sort(corners.begin(), corners.end(), [&](const Point &a, const Point &b) {
        return std::atan2(a[1] - mean[1], a[0] - mean[0]) <
               std::atan2(b[1] - mean[1], b[0] - mean[0]);
    });
    return corners;
}

/// The part of the convex region that is at least as near to p as to q.
std::vector<Point> aux_nearer(const std::vector<Point> &region, const Point &p, const Point &q) {
    // |x - p|^2 - |x - q|^2 = 2 (q - p)'x + |p|^2 - |q|^2 <= 0
    const auto side = [&](const Point &x) {
        return 2 * ((q[0] - p[0]) * x[0] + (q[1] - p[1]) * x[1]) + p[0] * p[0] + p[1] * p[1] -
               q[0] * q[0] - q[1] * q[1];
    };
    std::vector<Point> out;
    for (std::size_t i = 0; i < region.size(); ++i) {
        const Point &a = region[i], &b = region[(i + 1) % region.size()];
        const double sa = side(a), sb = side(b);
        if (sa <= 0) {
            out.push_back(a);
        }
        if ((sa < 0 && sb > 0) || (sa > 0 && sb < 0)) {
            const double t = sa / (sa - sb);
            out.push_back({a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])});
        }
    }
    return out;
}

/// The largest distance of a point of the polygon to the nearest of the points: each piece is cut
/// into the cells of the points, and the distance to a point is largest at a corner of its cell.
double aux_farthest_from_points(const Polygon &pgon, const std::vector<Point> &points) {
    double farthest = 0.0;
    for (const Polytope &piece : pgon.pieces()) {
        const std::vector<Point> corners = aux_corners(piece);
        for (const Point &p : points) {
            std::vector<Point> cell = corners;
            for (const Point &q : points) {
                if (q != p && !cell.empty()) {
                    cell = aux_nearer(cell, p, q);
                }
            }
            for (const Point &x : cell) {
                farthest = std::max(farthest, std::hypot(x[0] - p[0], x[1] - p[1]));
            }
        }
    }
    return farthest;
}

/// The points (N, 2) without the rows of NaN.
std::vector<Point> aux_points(const Tensor &points) {
    const std::vector<double> v = points.data();
    std::vector<Point> out;
    for (std::size_t i = 0; i + 1 < v.size(); i += 2) {
        if (!std::isnan(v[i])) {
            out.push_back({v[i], v[i + 1]});
        }
    }
    return out;
}


/// The result for an empty polygon: 0 against nothing, else Inf.
double aux_empty_distance(bool other_is_empty) {
    return other_is_empty ? 0.0 : std::numeric_limits<double>::infinity();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::hausdorff_distance are wrong.
void aux_check_inputs(const Tensor &points) {
    if (!(points.defined() && points.ndim() == 2 && points.size(-1) == 2)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("the points must be (N, 2), one per row"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Polygon::hausdorff_distance(const Tensor &points) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points);
    }

    // 1. an empty polygon
    if (pieces_.empty()) {
        return aux_empty_distance(points.size(0) == 0);
    }
    // 2. the points without the rows that separate regions
    const std::vector<Point> targets = aux_points(points);
    // 3. no point is near the polygon
    if (targets.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    // 4. the farthest of the points from the polygon and of the polygon from the points
    return std::max(aux_farthest(*this, points), aux_farthest_from_points(*this, targets));
}

double Polygon::hausdorff_distance(const Polygon &S) const {
    // check inputs
    InputChecks checks;

    // 1. an empty polygon
    if (pieces_.empty() || S.pieces_.empty()) {
        return aux_empty_distance(pieces_.empty() && S.pieces_.empty());
    }
    // 2. the vertices of each to the other
    return std::max(aux_farthest(S, vertices()), aux_farthest(*this, S.vertices()));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
