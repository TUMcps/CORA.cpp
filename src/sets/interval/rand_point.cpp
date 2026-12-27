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
// CORA: matrixSet/@intervalMatrix/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include "cora/global/rng.h"
#include "sets/cont_set/private/priv_rand_point.h"
#include "sets/interval/private/priv_vec.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <cstdint>
#include <string>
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


/// Every entry of the points (..., N, r, c) at the bound of its half.
Tensor aux_corners(const Tensor &points, const Tensor &inf, const Tensor &sup) {
    const Tensor lo = inf.expand_dims(-3), hi = sup.expand_dims(-3);
    return Tensor::where(points.greater((lo + hi) * 0.5), hi, lo);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::rand_point with a type are wrong.
void aux_check_inputs(int64_t num_samples, const std::string &type, int elem_rank) {
    priv_check_rand_point(num_samples, type);
    if (!(type == "standard" || (type == "extreme" && elem_rank == 2))) {
        CORA_FAIL(Error::not_supported, "the type '" + type +
                                            "' is not supported; use \"standard\", or \"extreme\" "
                                            "for an interval matrix");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Interval::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(num_samples, type, elem_rank_);
    }

    // 1. points between the bounds
    const Tensor points = rand_point_impl(num_samples, rng);
    // 2. extreme: every entry at the bound of its half
    return type == "extreme" ? aux_corners(points, inf_, sup_) : points;
}

Tensor Interval::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. an interval matrix: points of the stacked interval, read back as matrices
    if (elem_rank_ == 2) {
        const Tensor points = priv_vec(*this).rand_point_impl(num_samples, rng);
        return priv_unstack_columns(points, inf_.size(-2));
    }
    // 2. inf + diag(sup - inf) * u scales row i of the fractions u by the width of side i.
    const Tensor lo = inf_matrix();
    // 3. the points as columns (..., n, num_samples), returned as rows
    return (lo + (sup_matrix() - lo).diag().matmul(aux_fractions(lo, num_samples, rng)))
        .matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
