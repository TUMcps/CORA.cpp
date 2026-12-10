// rand_point - random points of an interval
//
// Each point is inf + u (sup - inf) with u uniform in [0, 1] per coordinate.
//
// Syntax:
//           P = I.rand_point();
//           P = I.rand_point(num_samples);
//           P = I.rand_point(num_samples, rng);
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n)
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//
// Outputs:
//           P - the points, one per row (batch..., N, n), N = num_samples
//
// See also: Zonotope::rand_point

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

#include "cora/global/rng.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Fractions U[0, 1] of shape (..., n, num_samples), on the backend and device of `like`.
Tensor aux_fractions(const Tensor &like, int64_t num_samples, Rng &rng) {
    std::vector<int64_t> shape = like.shape();
    shape.back() = num_samples;
    int64_t count = 1;
    for (const int64_t d : shape) {
        count *= d;
    }
    std::vector<double> u(count);
    rng.uniform(u.data(), u.size(), 0.0, 1.0);
    return Tensor::like(like, u, shape);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Interval::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. inf + diag(sup - inf) * u scales row i of the fractions u by the width of side i.
    const Tensor lo = inf_matrix();
    // 2. the points as columns (..., n, num_samples), returned as rows
    return (lo + (sup_matrix() - lo).diag().matmul(aux_fractions(lo, num_samples, rng)))
        .matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
