// rand_point - random points of a polygon
//
// The points are uniform in the region: a triangle of the fans of the disjoint parts is drawn by
// area, then a point uniform in it (the unit square folded into the triangle). Raises
// Error::empty_set for a polygon without area. While the programs are checked (linprog_checked), a
// point that rounding puts outside of every piece (contains) is drawn again.
//
// Extreme points are different vertices of the outer boundary as long as there are enough; beyond,
// all vertices and then points of its edges, the closing edge of every region included. "all" gives
// the vertices. The boundary of a hole is not drawn.
//
// Syntax:
//           X = pgon.rand_point();
//           X = pgon.rand_point(num_samples);
//           X = pgon.rand_point(num_samples, rng);
//           X = pgon.rand_point(num_samples, type, rng);
//           X = pgon.rand_point("all");
//
// Inputs:
//           pgon - a polygon with an area
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - "standard" (default) or "extreme"
//
// Outputs:
//           X - the points (N, 2), N = num_samples
//
// See also: contains, triangulation

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       25-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polygon/polygon.h"
#include "sets/cont_set/private/priv_rand_point.h"
#include "sets/polygon/private/priv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The triangles -----------------------------------------------------------------------------------

/// The triangles of the polygon's disjoint parts, with the running total of their areas.
struct Triangles {
    std::vector<std::array<Point, 3>> corners;
    std::vector<double> cumulative;
    double total = 0;
};

/// The triangles that cover the polygon; a polygon without area has none to sample.
Triangles aux_triangles(const Polygon &P) {
    Triangles triangles;
    for (const Piece &part : priv_disjoint(priv_hosts(P))) {
        for (std::size_t i = 1; i + 1 < part.size(); ++i) {
            triangles.corners.push_back({part[0], part[i], part[i + 1]});
            triangles.total += priv_area({part[0], part[i], part[i + 1]});
            triangles.cumulative.push_back(triangles.total);
        }
    }
    if (triangles.corners.empty()) {
        CORA_FAIL(Error::empty_set, "the polygon has no area to sample");
    }
    return triangles;
}

/// The points (x, y per point) from the uniform draws u: a triangle by its area, then a point of
/// the unit square folded into it.
std::vector<double> aux_fold_into_triangles(const Triangles &T, const std::vector<double> &u,
                                            int64_t num_samples) {
    std::vector<double> out;
    for (int64_t k = 0; k < num_samples; ++k) {
        const double pick = u[3 * k] * T.total;
        std::size_t t = 0;
        while (t + 1 < T.cumulative.size() && T.cumulative[t] < pick) {
            ++t;
        }
        double s = u[3 * k + 1], r = u[3 * k + 2];
        if (s + r > 1) {
            s = 1 - s, r = 1 - r;
        }
        const auto &[a, b, c] = T.corners[t];
        out.insert(out.end(), {a[0] + s * (b[0] - a[0]) + r * (c[0] - a[0]),
                               a[1] + s * (b[1] - a[1]) + r * (c[1] - a[1])});
    }
    return out;
}


/// Draws every point that no piece holds again, at most 100 times.
void aux_draw_held(const Triangles &T, const std::vector<Piece> &pieces, Rng &rng,
                   std::vector<double> &points) {
    const auto held = [&](std::size_t k) {
        return std::any_of(pieces.begin(), pieces.end(), [&](const Piece &v) {
            return priv_piece_holds(v, {points[k], points[k + 1]});
        });
    };
    for (std::size_t k = 0; k < points.size(); k += 2) {
        for (int tries = 0; !held(k); ++tries) {
            if (tries == 100) {
                CORA_FAIL(Error::solver_issue, "the points are not proved to lie in the set");
            }
            std::vector<double> u(3);
            rng.uniform(u.data(), u.size(), 0, 1);
            const std::vector<double> x = aux_fold_into_triangles(T, u, 1);
            points[k] = x[0];
            points[k + 1] = x[1];
        }
    }
}


// The boundary ------------------------------------------------------------------------------------

/// An edge of the boundary, from a vertex to the next one of its region.
using Edge = std::array<Point, 2>;

/// The edges of the outline V (p, 2), whose regions are separated by NaN rows.
std::vector<Edge> aux_edges(const Tensor &V) {
    const std::vector<double> v = V.data();
    std::vector<Edge> edges;
    std::size_t first = 0; // the first edge of the region
    for (std::size_t k = 0; k + 1 < v.size(); k += 2) {
        if (std::isnan(v[k])) {
            first = edges.size();
            continue;
        }
        // the edge closes the region until the next vertex takes its end
        const Point p = {v[k], v[k + 1]};
        if (edges.size() > first) {
            edges.back()[1] = p;
        }
        edges.push_back({p, edges.size() > first ? edges[first][0] : p});
    }
    return edges;
}

/// N points (x, y per point): different vertices, and beyond them all vertices and random points of
/// random edges.
std::vector<double> aux_extreme(const std::vector<Edge> &edges, std::size_t N, Rng &rng) {
    std::vector<double> out;
    for (const std::size_t k : priv_random_subset(edges.size(), std::min(N, edges.size()), rng)) {
        out.insert(out.end(), {edges[k][0][0], edges[k][0][1]});
    }
    while (out.size() < 2 * N) {
        const auto pick = std::size_t(rng.uniform(0.0, double(edges.size())));
        const auto &[a, b] = edges[std::min(pick, edges.size() - 1)];
        const double t = rng.uniform(0.0, 1.0);
        out.insert(out.end(), {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])});
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Polygon::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. the triangles that cover the polygon
    const Triangles triangles = aux_triangles(*this);
    // 2. the draws
    std::vector<double> u(3 * std::size_t(num_samples));
    // 3. uniform
    rng.uniform(u.data(), u.size(), 0, 1);
    // 4. the points
    std::vector<double> out = aux_fold_into_triangles(triangles, u, num_samples);
    // 5. checked: each in a piece
    if (linprog_checked()) {
        aux_draw_held(triangles, priv_hosts(*this), rng, out);
    }
    // 6. as a tensor
    return Tensor::like(like_, out, {num_samples, 2});
}

Tensor Polygon::rand_point_type_impl(int64_t num_samples, const std::string &type, Rng &rng) const {
    // 1. "extreme" is the only other type
    if (type != "extreme") {
        return ContSet::rand_point_type_impl(num_samples, type, rng);
    }
    // 2. the edges of the outer boundary: the vertices are their starts
    const std::vector<Edge> edges = aux_edges(vertices());
    // 3. none: nothing to draw
    if (edges.empty()) {
        CORA_FAIL(Error::empty_set, "the empty polygon has no extreme points");
    }
    // 4. different vertices, then points of the edges
    return Tensor::like(like_, aux_extreme(edges, std::size_t(num_samples), rng), {num_samples, 2});
}

Tensor Polygon::rand_point_all_impl() const {
    // 1. the edges of the outer boundary
    const std::vector<Edge> edges = aux_edges(vertices());
    // 2. room for their starts
    std::vector<double> out;
    // 3. the start of each
    for (const Edge &e : edges) {
        out.insert(out.end(), {e[0][0], e[0][1]});
    }
    // 4. as a tensor
    return Tensor::like(like_, out, {int64_t(edges.size()), 2});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
