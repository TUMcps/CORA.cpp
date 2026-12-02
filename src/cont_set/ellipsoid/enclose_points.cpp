// enclose_points - an ellipsoid that contains a point cloud, as CORA's ellipsoid.enclosePoints
//
// A degenerate cloud gives a degenerate ellipsoid. In one dimension the ellipsoid is the range;
// in more, the axes are the singular vectors of the covariance and the radii the largest
// coordinates, scaled so that the farthest point is on the boundary. Points that all coincide
// give that point, where CORA raises an error (docs/cora-differences.md). "min-vol" (the minimum-
// volume ellipsoid, an SDP) is Error::not_supported.
//
// Syntax:
//           Ellipsoid E = Ellipsoid::enclose_points(points);
//           Ellipsoid E = Ellipsoid::enclose_points(points, "cov");
//
// Inputs:
//           points - the points (p, n), one per row, at least one
//           method - "cov" (default) or "min-vol"
//
// Outputs:
//           E - the mean as the center, the points rotated onto the subspace they span
//
// See also: Interval::enclose_points, Zonotope::enclose_points
//
// References:
//    [1] S. Boyd, L. Vandenberghe. "Convex Optimization", Cambridge University Press, 2004.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Victor Gassmann
// CORA: contSet/@ellipsoid/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "global/format.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Degenerate clouds -------------------------------------------------------------------------------

/// The shape matrix and center of the ellipsoid of the centered points (k, p), k >= 1 of them
/// spanning R^k, in the same coordinates; method "cov" only.
std::pair<Tensor, Tensor> aux_reduced(const Tensor &points, const std::string &method) {
    const int64_t k = points.shape()[0], count = points.shape()[1];
    const Tensor origin = points.zeros_like({k, 1});
    if (k == 1) {
        // the range of the points is exact in one dimension
        const Tensor high = points.max(1, true), low = points.min(1, true);
        const Tensor radius = (high - low) * 0.5;
        return {radius.multiply(radius), (high + low) * 0.5};
    }
    if (method != "cov")
        CORA_FAIL(Error::not_supported,
                  "enclose_points: the method '" + method + "' needs an SDP solver");
    // the sample covariance of the points, normalized by p - 1
    const Tensor deviations = points - points.mean(1, true);
    const Tensor covariance = deviations.matmul(deviations.matrix_transpose()) / double(count - 1);
    const Tensor U = covariance.svd()[0];
    const Tensor oriented = U.matrix_transpose().matmul(points);
    // the radius of each axis is its largest coordinate, as CORA takes it
    const Tensor radius = oriented.max(1, true).maximum(oriented.min(1, true));
    const Tensor scaled = oriented.square().divide(radius.square()).sum(0, true);
    const Tensor B = radius.square().diag() * scaled.max().item();
    return {priv_congruence(U, B), origin};
}


// Spanning clouds ---------------------------------------------------------------------------------

/// The ellipsoid of a cloud (n, p) around its mean c that spans R^n, n >= 2, method "cov", in
/// CORALean's order (Ellipsoid.enclosePointsCov at the rotations T and U): the generators
/// G = T U diag(nt sqrt(maxDist)) and the shape G G', bit for bit on lean.
Ellipsoid aux_full_rank(const Tensor &c, const Tensor &centered, const Tensor &T) {
    const int64_t count = centered.shape()[1];
    const Tensor rotated = T.matrix_transpose().matmul(centered);
    // the sample covariance in the rotated coordinates, normalized by p - 1
    const Tensor deviations = rotated - rotated.mean(1, true);
    const Tensor covariance = deviations.matmul(deviations.matrix_transpose()) / double(count - 1);
    const Tensor U = covariance.svd()[0];
    const Tensor oriented = U.matrix_transpose().matmul(rotated);
    // the radius of each axis is its largest coordinate, as CORA takes it
    const Tensor radius = oriented.max(1, true).maximum(oriented.min(1, true));
    const Tensor ratio = oriented.divide(radius);
    const double max_dist = ratio.multiply(ratio).sum(0, true).max().item();
    const Tensor G = T.matmul(U).multiply((radius * std::sqrt(max_dist)).matrix_transpose());
    return {c.squeeze(-1), G.matmul(G.matrix_transpose())};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::enclose_points are wrong.
void aux_check_inputs(const Tensor &points_rows, const std::string &method) {
    if (!(points_rows.defined() && points_rows.ndim() == 2 && points_rows.numel() > 0))
        CORA_FAIL(Error::wrong_value,
                  std::string("enclose_points: points must be a nonempty matrix (p, n)"));
    if (!(method == "cov" || method == "min-vol"))
        CORA_FAIL(Error::wrong_value,
                  "enclose_points: the method must be 'cov' or 'min-vol', got '" + method + "'");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::enclose_points(const Tensor &points_rows, const std::string &method) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(points_rows, method);

    // 1. the points as CORA's columns (n, p)
    const Tensor points = points_rows.matrix_transpose();
    // 2. sizes
    const int64_t n = points.shape()[0], count = points.shape()[1];
    // 3. the mean
    const Tensor c = points.mean(1, true);
    // 4. centered
    const Tensor centered = points - c;
    // 5. the padded cloud has a full rotation T, even for fewer points than dimensions
    const Tensor padded =
        count < n ? Tensor::concat({centered, centered.zeros_like({n, n - count})}, 1) : centered;
    // 6. the rotation
    const Tensor T = padded.svd()[0];
    // 7. the rank
    const int64_t rank = padded.matrix_rank();
    // 8. a cloud of one point is that point
    if (rank == 0) return {c.squeeze(-1), points.zeros_like({n, n})};
    // 9. a cloud that spans the space: CORALean's order
    if (rank == n && n >= 2 && method == "cov") return aux_full_rank(c, centered, T);
    // 10. the reduced ellipsoid
    const auto [Q_reduced, q_reduced] =
        aux_reduced(T.matrix_transpose().matmul(centered).slice(0, 0, rank), method);
    // 11. missing directions
    const int64_t missing = n - rank;
    // 12. back in the original space: the directions without spread get no extent
    const Tensor Q_full =
        missing > 0 ? Tensor::block_diag({Q_reduced, points.zeros_like({missing, missing})})
                    : Q_reduced;
    // 13. the full center
    const Tensor q_full =
        missing > 0 ? Tensor::concat({q_reduced, points.zeros_like({missing, 1})}, 0) : q_reduced;
    // 14. the ellipsoid
    return {(T.matmul(q_full) + c).squeeze(-1), priv_congruence(T, Q_full)};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
