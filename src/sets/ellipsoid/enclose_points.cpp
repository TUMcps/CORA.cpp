// enclose_points - an ellipsoid that contains a point cloud
//
// In one dimension the ellipsoid is the range. In more, "cov" takes the mean as the center, the
// singular vectors of the covariance of the points as the axes and the largest coordinates as the
// radii, scaled so that the farthest point is on the boundary; "min-vol" is the ellipsoid of least
// volume (priv_min_volume). A cloud that does not span the
// space gives a degenerate ellipsoid, a single point that point (the MATLAB implementation raises
// an error, docs/cora-differences.md). The sums run in the order of the formalized definition on
// the lean backend, bit for bit.
//
// Syntax:
//           E = Ellipsoid::enclose_points(points);
//           E = Ellipsoid::enclose_points(points, method);
//
// Inputs:
//           points - the points (p, n), one per row, at least one
//           method - how the ellipsoid is found (optional):
//             "cov" (default)   from the covariance of the points
//             "min-vol"         the ellipsoid of least volume, by a semidefinite program
//
// Outputs:
//           E - an ellipsoid that contains every point
//
// Guarantee: outer
//
// See also: Interval::enclose_points, Zonotope::enclose_points
//
// References:
//    [1] S. Boyd, L. Vandenberghe. "Convex Optimization", Cambridge University Press, 2004.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Victor Gassmann
// CORA: contSet/@ellipsoid/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/ellipsoid/methods.h"
#include "sets/ellipsoid/private/priv.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Spanning clouds ---------------------------------------------------------------------------------

/// The ellipsoid of a cloud (n, p) around its mean c that spans R^n, n >= 2, method "cov", in
/// a fixed order (at the rotations T and U): the generators
/// G = T U diag(nt sqrt(maxDist)) and the shape G G', bit for bit on lean.
Ellipsoid aux_full_rank(const Tensor &c, const Tensor &centered, const Tensor &T) {
    const int64_t count = centered.shape()[1];
    const Tensor rotated = T.matrix_transpose().matmul(centered);
    // the sample covariance in the rotated coordinates, normalized by p - 1
    const Tensor deviations = rotated - rotated.mean(1, true);
    const Tensor covariance = deviations.matmul(deviations.matrix_transpose()) / double(count - 1);
    const Tensor U = covariance.svd()[0];
    const Tensor oriented = U.matrix_transpose().matmul(rotated);
    // the radius of each axis is its largest coordinate
    const Tensor radius = oriented.max(1, true).maximum(oriented.min(1, true));
    const Tensor ratio = oriented.divide(radius);
    const double max_dist = ratio.multiply(ratio).sum(0, true).max().item();
    const Tensor G = T.matmul(U).multiply((radius * std::sqrt(max_dist)).matrix_transpose());
    return {c.squeeze(-1), G.matmul(G.matrix_transpose())};
}

/// The rotation T of the centered cloud (n, p) and its rank. The cloud is padded, so T is a full
/// rotation even for fewer points than dimensions.
std::pair<Tensor, int64_t> aux_rotation(const Tensor &centered) {
    const int64_t n = centered.shape()[0], count = centered.shape()[1];
    const Tensor padded =
        count < n ? Tensor::concat({centered, centered.zeros_like({n, n - count})}, 1) : centered;
    return {padded.svd()[0], padded.matrix_rank()};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::enclose_points are wrong.
void aux_check_inputs(const Tensor &points_rows, const std::string &method) {
    if (!(points_rows.defined() && points_rows.ndim() == 2 && points_rows.numel() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("points must be a nonempty matrix (p, n)"));
    }
    if (!methods::ellipsoid_enclose_points().has(method)) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'cov' or 'min-vol', got '" + method + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid priv_enclose_points_by(const Tensor &points_rows, const std::string &method) {
    // check inputs
    InputChecks checks;

    // 1. the points as columns (n, p)
    const Tensor points = points_rows.matrix_transpose();
    // 2. the dimension
    const int64_t n = points.shape()[0];
    // 3. the mean
    const Tensor c = points.mean(1, true);
    // 4. centered
    const Tensor centered = points - c;
    // 5. its rotation and rank
    const auto [T, rank] = aux_rotation(centered);
    // 6. a cloud of one point is that point
    if (rank == 0) {
        return {c.squeeze(-1), points.zeros_like({n, n})};
    }
    // 7. a cloud that spans the space: the fixed order
    if (rank == n && n >= 2 && method == "cov") {
        return aux_full_rank(c, centered, T);
    }
    // 8. otherwise the cloud has fewer directions of spread
    return priv_ellipsoid_enclose_flat(c, centered, T, rank, method == "min-vol");
}


Ellipsoid Ellipsoid::enclose_points(const Tensor &points_rows, const std::string &method) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points_rows, method);
    }

    // 1. by the method of that name, of the library or an own one
    return methods::ellipsoid_enclose_points().call(method, points_rows);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
