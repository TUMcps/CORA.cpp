// priv_flat_enclosure - the enclosing ellipsoid of a cloud that spans no plane
//
// The cloud rotated into the frame of its singular vectors is enclosed in its own dimension (a
// range in one dimension, else by the method) and rotated back with no extent in the directions
// without spread. Also the path of clouds in one dimension and of the method "min-vol".
// Numerical: no proof covers it.
//
// Syntax:
//           Ellipsoid E = priv_ellipsoid_enclose_flat(c, centered, T, rank, least);
//
// Inputs:
//           c - mean of the points (n, 1)
//           centered - the centered points (n, p)
//           T - rotation (n, n) of the centered cloud
//           rank - rank of the centered cloud, at least 1
//           least - whether the ellipsoid of least volume is taken, not the covariance one
//
// Outputs:
//           E - an ellipsoid that contains the points
//
// See also: Ellipsoid::enclose_points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/ellipsoid/flat_enclosure

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstdint>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Degenerate clouds -------------------------------------------------------------------------------

/// The shape matrix and center of the ellipsoid of the centered points (k, p), k >= 1 of them
/// spanning R^k, in the same coordinates.
std::pair<Tensor, Tensor> aux_reduced(const Tensor &points, bool least) {
    const int64_t k = points.shape()[0], count = points.shape()[1];
    const Tensor origin = points.zeros_like({k, 1});
    if (k == 1) {
        // the range of the points is exact in one dimension
        const Tensor high = points.max(1, true), low = points.min(1, true);
        const Tensor radius = (high - low) * 0.5;
        return {radius.multiply(radius), (high + low) * 0.5};
    }
    if (least) {
        return priv_min_volume(points);
    }
    // the sample covariance of the points, normalized by p - 1
    const Tensor deviations = points - points.mean(1, true);
    const Tensor covariance = deviations.matmul(deviations.matrix_transpose()) / double(count - 1);
    const Tensor U = covariance.svd()[0];
    const Tensor oriented = U.matrix_transpose().matmul(points);
    // the radius of each axis is its largest coordinate
    const Tensor radius = oriented.max(1, true).maximum(oriented.min(1, true));
    const Tensor scaled = oriented.square().divide(radius.square()).sum(0, true);
    const Tensor B = radius.square().diag() * scaled.max().item();
    return {priv_congruence(U, B), origin};
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The ellipsoid of a cloud that does not span the space: the reduced ellipsoid of the cloud in the
/// rotation T, back in the original space with no extent in the directions without spread.
Ellipsoid priv_ellipsoid_enclose_flat(const Tensor &c, const Tensor &centered, const Tensor &T,
                                      int64_t rank, bool least) {
    // 1. the reduced ellipsoid of the cloud in the rotated frame
    const int64_t n = centered.shape()[0];
    const auto [Q_reduced, q_reduced] =
        aux_reduced(T.matrix_transpose().matmul(centered).slice(0, 0, rank), least);
    // 2. no extent in the directions without spread
    const int64_t missing = n - rank;
    const Tensor Q_full =
        missing > 0 ? Tensor::block_diag({Q_reduced, centered.zeros_like({missing, missing})})
                    : Q_reduced;
    const Tensor q_full =
        missing > 0 ? Tensor::concat({q_reduced, centered.zeros_like({missing, 1})}, 0) : q_reduced;
    // 3. back to the original space
    return {(T.matmul(q_full) + c).squeeze(-1), priv_congruence(T, Q_full)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
