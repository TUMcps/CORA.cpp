// vertices - the outline of a two-dimensional ellipsoid
//
// The points q + G (cos t, sin t) for 256 equal steps of t, counter-clockwise, in the factor G of
// the symmetric root of Q; a point gives its single vertex. CORA supports vertices of ellipsoids in
// one dimension only and draws a 2D ellipsoid by its own points.
//
// Syntax:
//           V = E.vertices();
//
// Inputs:
//           -
//
// Outputs:
//           V - the polygons, one per batch member
//
// See also: vertices_3d, interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of points of an outline.
constexpr int kPoints = 256;

/// The outline of the ellipsoid number b: the points c + G (cos t, sin t) with the center qs and
/// the generators g (2 x 2).
Outline aux_outline(const std::vector<double> &qs, const double *g, std::size_t b) {
    Outline outline;
    for (int k = 0; k < kPoints; ++k) {
        const double t = 2.0 * std::numbers::pi * k / kPoints, c = std::cos(t), s = std::sin(t);
        outline.push_back({qs[2 * b] + g[0] * c + g[1] * s, qs[2 * b + 1] + g[2] * c + g[3] * s});
    }
    return outline;
}

/// The outlines of all members, centers qs and generators Gs (2 x 2 each).
std::vector<Outline> aux_outlines(const std::vector<double> &qs, const std::vector<double> &Gs) {
    std::vector<Outline> out;
    out.reserve(qs.size() / 2);
    for (std::size_t b = 0; b < qs.size() / 2; ++b) {
        out.push_back(aux_outline(qs, &Gs[4 * b], b));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Outline> Ellipsoid::vertices_impl() const {
    // 1. empty: refused
    if (priv_is_empty(*this)) {
        CORA_FAIL(Error::empty_set, "vertices: the ellipsoid is empty");
    }
    // 2. the symmetric root of Q has a positive determinant, so the outline runs counter-clockwise
    const Tensor G = priv_generator_columns(Q_).matmul(Q_.svd()[0].matrix_transpose());
    // 3. centers and generators
    const std::vector<double> qs = q_.data(), Gs = G.data();
    // 4. one outline per member
    return aux_outlines(qs, Gs);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
