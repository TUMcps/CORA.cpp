// rand_point - random points of a box, as CORA's interval.randPoint
//
// Syntax:
//           P = I.rand_point(N, rng);
//
// Inputs:
//           N - number of points
//           rng - random numbers (a seed makes them repeatable)
//
// Outputs:
//           P - points uniform in the box, rows (..., N, n)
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

#include "cora/global/rng.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Fractions U[0, 1] of shape (..., n, N), on the backend and device of `like`.
Tensor aux_fractions(const Tensor &like, int64_t N, Rng &rng) {
    std::vector<int64_t> shape = like.shape();
    shape.back() = N;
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

Tensor Interval::rand_point_impl(int64_t N, Rng &rng) const {
    // 1. inf + diag(sup - inf) * u scales row i of the fractions u by the width of side i.
    const Tensor lo = inf_matrix();
    // 2. CORA's columns (..., n, N), as rows
    return (lo + (sup_matrix() - lo).diag().matmul(aux_fractions(lo, N, rng))).matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
