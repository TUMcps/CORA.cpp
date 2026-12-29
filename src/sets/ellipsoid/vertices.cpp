// vertices - points whose convex hull contains an ellipsoid (an enclosure)
//
// E = q + G B with the symmetric root G of Q and the unit ball B. In the plane the 256 points
// q + G (cos t, sin t) / cos(pi / 256) for equal steps of t, counter-clockwise: the polygon
// circumscribed around the ellipse (its edges touch it). In space the vertices of the zonotope
// q + G Z of a zonotope Z of 20 generators around the unit ball (unit_ball_generators); in any
// other dimension those of the parallelotope zonotope("outer:box"), exact in one dimension. The
// empty ellipsoid is refused.
//
// Syntax:
//           V = E.vertices();
//
// Inputs:
//           E - an ellipsoid of dimension n, not empty
//
// Outputs:
//           V - points (batch..., p, n) whose hull contains E, counter-clockwise in the plane
//
// See also: ContSet::vertices, zonotope, interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/vertices_.m
// CORA: contSet/@ellipsoid/plot3D.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/sphere.h"
#include "sets/cont_set/private/priv_vertex_tensor.h"
#include "sets/ellipsoid/private/priv.h"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of points of the polygon in the plane.
constexpr int kPoints = 256;

/// The number of generators of the zonotope around the unit ball in space.
constexpr int kBallGenerators = 20;

/// The circumscribed polygon of the ellipse with the center qs[2b..] and the generators g (2 x 2,
/// row-major), as rows: points on the ellipse scaled from the center by 1 / cos(pi / kPoints).
std::vector<double> aux_polygon(const std::vector<double> &qs, const double *g, std::size_t b) {
    const double out = 1.0 / std::cos(std::numbers::pi / kPoints);
    std::vector<double> rows;
    rows.reserve(2 * kPoints);
    for (int k = 0; k < kPoints; ++k) {
        const double t = 2.0 * std::numbers::pi * k / kPoints, c = out * std::cos(t),
                     s = out * std::sin(t);
        rows.push_back(qs[2 * b] + g[0] * c + g[1] * s);
        rows.push_back(qs[2 * b + 1] + g[2] * c + g[3] * s);
    }
    return rows;
}

/// The circumscribed polygons of all members, centers qs and generators Gs (2 x 2 each).
std::vector<std::vector<double>> aux_polygons(const std::vector<double> &qs,
                                              const std::vector<double> &Gs) {
    std::vector<std::vector<double>> members;
    members.reserve(qs.size() / 2);
    for (std::size_t b = 0; b < qs.size() / 2; ++b) {
        members.push_back(aux_polygon(qs, &Gs[4 * b], b));
    }
    return members;
}

/// The generators (kBallGenerators, 3), one per row, of a zonotope around the unit ball.
Tensor aux_ball(const Tensor &like) {
    std::vector<double> rows;
    for (const Point3 &d : unit_ball_generators(kBallGenerators)) {
        rows.insert(rows.end(), d.begin(), d.end());
    }
    return Tensor::like(like, rows, {kBallGenerators, 3});
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::vertices_impl() const {
    // 1. empty: refused
    if (priv_is_empty(*this)) {
        CORA_FAIL(Error::empty_set, "the ellipsoid is empty");
    }
    // 2. the symmetric root G of Q, E = q + G B; its determinant is not negative
    const Tensor G = priv_generator_columns(Q_).matmul(Q_.svd()[0].matrix_transpose());
    // 3. in the plane the circumscribed polygon, counter-clockwise
    if (dim() == 2) {
        return priv_vertex_tensor(aux_polygons(q_.data(), G.data()), q_);
    }
    // 4. in space the image q + G Z of a zonotope Z around the unit ball, generators as rows
    if (dim() == 3) {
        return Zonotope(q_, aux_ball(q_).matmul(G.matrix_transpose())).vertices();
    }
    // 5. elsewhere the parallelotope q + G [-1, 1]^n, as computed: no proof that it holds the set
    const LinProgCheckScope unchecked("off");
    // 6. its vertices
    return zonotope("outer:box").vertices();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
