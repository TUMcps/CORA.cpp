// priv_norm_zonotope - zonotopes around and inside an ellipsoid, by the Euclidean zonotope norm
//
// With the unit vectors p_1, ..., p_m of an equal-area partition of the sphere and a root R of the
// shape matrix (R R' = Q) the generators are R p_i / s [1]: around the ellipsoid if s is the
// distance of the boundary of the zonotope of the p_i to 0, inside it if s is at least the largest
// norm of its points. Opposite vectors are one generator twice: where a partition has some, the
// zonotope takes one half of that of 2 m regions, for an odd m of 2 m + 2 without the pole.
//
// Syntax:
//           Tensor P = priv_sphere_points(like, n, total);
//           Tensor G = priv_norm_zonotope(R, m, scale);
//
// Inputs:
//           like - a tensor of the dtype and device of the result
//           n - the dimension of the space
//           total - the number N of points
//           R - root of the shape matrix (n, r), r the rank
//           m - the number of generators
//           scale - how s is found, which decides whether the zonotope is around or inside
//
// Outputs:
//           P - the points of the partition of the unit sphere, one per row (N, n)
//           G - the generators, one per row (m, n)
//
// See also: Ellipsoid::zonotope, Zonotope::norm, Zonotope::minnorm
//
// References:
//    [1] V. Gassmann, M. Althoff. "Scalable zonotope-ellipsoid conversions using the Euclidean
//        zonotope norm", ACC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_encZonotope.m
// CORA: contSet/@ellipsoid/private/priv_inscZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/eq_point_set.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether two of the unit vectors, one per row of P, are parallel.
bool aux_aligned(const Tensor &P) {
    const Tensor cosines = P.matmul(P.matrix_transpose()) - P.eye_like(P.shape()[0]);
    return cosines.abs().max().item() > 1.0 - default_tol(P.dtype());
}

/// The unit vectors (m, r) of a zonotope, one per row, no two of them parallel where that is
/// possible.
Tensor aux_directions(const Tensor &like, int64_t r, int64_t m) {
    if (r == 1) {
        return like.ones_like({1, 1});
    }
    const Tensor P = priv_sphere_points(like, r, m);
    if (!aux_aligned(P)) {
        return P;
    }
    // half of a symmetric partition; for an odd number one more, without the pole
    const int64_t odd = m % 2;
    return priv_sphere_points(like, r, 2 * (m + odd)).slice(0, odd, m + odd);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_sphere_points(const Tensor &like, int64_t n, int64_t total) {
    // 1. the coordinates
    std::vector<double> flat;
    // 2. of all points
    for (const std::vector<double> &p : eq_point_set(int(n - 1), int(total))) {
        flat.insert(flat.end(), p.begin(), p.end());
    }
    // 3. one point per row
    return Tensor::like(like, flat, {total, n});
}

Tensor priv_norm_zonotope(const Tensor &R, int64_t m, NormScale scale) {
    // 1. the rank, and whether the zonotope is around
    const int64_t r = R.shape()[1];
    const bool outer = scale == NormScale::distance;
    // 2. the zonotope of the unit vectors
    const Zonotope Z(R.zeros_like({r}), aux_directions(R, r, m));
    // 3. its smallest or largest norm
    const Tensor::Norm two = Tensor::Norm::two;
    const double s = outer ? Z.minnorm().first.item()
                           : Z.norm(two, scale == NormScale::norm ? "exact" : "ub_convex").item();
    // 4. vectors in a plane enclose nothing
    if (!(s > default_tol(R.dtype()))) {
        CORA_FAIL(Error::wrong_value, "the " + std::to_string(m) +
                                          " directions do not span the ellipsoid; take more "
                                          "generators");
    }
    // 5. the generators, scaled
    return Z.generators().matmul(R.matrix_transpose()) * (1.0 / s);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
