// vertices - points whose convex hull contains a capsule (an enclosure)
//
// C = c + [-1, 1] g + r B. In the plane two half circles of 500 points each around c + g and
// c - g, from the angle of g minus a quarter turn, at the radius r / cos(delta / 2) for the step
// delta = pi / 499: the polygon circumscribed around the outline (its edges touch the circles). In
// any other dimension the vertices of a zonotope around it: the generator g and the radius times
// the generators of a zonotope around the unit ball, 20 in space (unit_ball_generators) and the n
// axes elsewhere (exact in one dimension). A capsule with |g| and r below numerics::kVerticesPoint
// in the plane is the point c; an empty member is rows of NaN (ContSet::vertices).
//
// Syntax:
//           V = C.vertices();
//
// Inputs:
//           C - a capsule of dimension n
//
// Outputs:
//           V - points (batch..., p, n) whose hull contains C, counter-clockwise in the plane
//
// See also: ContSet::vertices, zonotope, Zonotope::vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/vertices_.m
// CORA: contSet/@capsule/plot3D.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_vertex_tensor.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/geometry.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/sphere.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of points of each half circle in the plane.
constexpr int kPoints = 500;

/// The number of generators of the zonotope around the unit ball in space.
constexpr int kBallGenerators = 20;

/// The circumscribed outline of one planar capsule, center c, generator g, radius r, as rows: two
/// half circles around the ends of the axis; a point if the capsule is one.
std::vector<double> aux_outline(const double *c, const double *g, double r) {
    const double length = std::hypot(g[0], g[1]);
    if (length <= numerics::kVerticesPoint && r <= numerics::kVerticesPoint) {
        return {c[0], c[1]};
    }
    // the half circle around c + sign g that starts at `start` and turns by half a circle
    const double angle0 = length > 0 ? std::atan2(g[1], g[0]) : 0.0,
                 step = std::numbers::pi / (kPoints - 1), out = r / std::cos(step / 2);
    std::vector<double> rows;
    for (int half = 0; half < 2; ++half) {
        const double sign = half == 0 ? 1.0 : -1.0,
                     start = angle0 + (half == 0 ? -1 : 1) * std::numbers::pi / 2;
        for (int k = 0; k < kPoints; ++k) {
            rows.push_back(c[0] + sign * g[0] + out * std::cos(start + step * k));
            rows.push_back(c[1] + sign * g[1] + out * std::sin(start + step * k));
        }
    }
    return rows;
}

/// The generators (k, n) of the zonotope around one capsule: g and r times those around the unit
/// ball, as rows.
std::vector<double> aux_generators(const double *g, double r, std::size_t n) {
    std::vector<double> rows(g, g + n);
    if (n == 3) {
        for (const Point3 &d : unit_ball_generators(kBallGenerators)) {
            rows.insert(rows.end(), {r * d[0], r * d[1], r * d[2]});
        }
        return rows;
    }
    for (std::size_t i = 0; i < n; ++i) {
        rows.insert(rows.end(), n, 0.0);
        rows[rows.size() - n + i] = r;
    }
    return rows;
}

/// The vertices of one capsule as rows: its outline in the plane, else its zonotope's.
std::vector<double> aux_member(const double *c, const double *g, double r, std::size_t n,
                               const Tensor &like) {
    if (n == 2) {
        return aux_outline(c, g, r);
    }
    const std::vector<double> G = aux_generators(g, r, n);
    const auto rows = static_cast<int64_t>(G.size() / n), dims = static_cast<int64_t>(n);
    return Zonotope(Tensor::like(like, std::vector<double>(c, c + n), {dims}),
                    Tensor::like(like, G, {rows, dims}))
        .vertices()
        .data();
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Capsule::vertices_impl() const {
    // 1. center, generator and radius of every member as plain numbers
    const std::vector<double> cs = c_.data(), gs = g_.data(), rs = r_.data();
    const auto n = static_cast<std::size_t>(dim());
    // 2. which members are empty
    const std::vector<uint8_t> empty = empty_.flags(r_.shape());
    // 3. no points yet, which an empty member keeps
    std::vector<std::vector<double>> members(rs.size());
    // 4. the points of each nonempty member
    for (std::size_t b = 0; b < rs.size(); ++b) {
        if (!empty[b]) {
            members[b] = aux_member(&cs[n * b], &gs[n * b], rs[b], n, c_);
        }
    }
    // 5. one tensor, a member with fewer points repeating its last
    return priv_vertex_tensor(members, c_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
