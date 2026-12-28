// rand_point - random points of an interval
//
// Each point is inf + u (sup - inf) with u uniform in [0, 1] per coordinate. The extreme points of
// an interval of d sides of positive width are different vertices as long as there are enough;
// beyond its 2^d vertices, all vertices first and then points with one coordinate drawn between its
// bounds. The members of a batch share the choice of the ends. Every entry of an extreme matrix is
// at a bound.
//
// Syntax:
//           P = I.rand_point();
//           P = I.rand_point(num_samples);
//           P = I.rand_point(num_samples, rng);
//           P = I.rand_point(num_samples, type, rng);
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n)
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - the kind of the points, optional ("uniform": the same as "standard",
//             "gaussian": rand_point_gaussian of a single interval):
//             "standard" (default)   points of the whole interval
//             "extreme"              vertices, then points of the facets
//
// Outputs:
//           P - the points, one per row (batch..., N, n), N = num_samples
//
// See also: Zonotope::rand_point

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       02-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/randPoint_.m
// CORA: matrixSet/@intervalMatrix/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include "cora/global/rng.h"
#include "sets/cont_set/private/priv_rand_point.h"
#include "sets/interval/private/priv_vec.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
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


// Vertices ----------------------------------------------------------------------------------------

/// The coordinates of positive width in some member of the interval.
std::vector<std::size_t> aux_free_sides(const Interval &I) {
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    const auto n = std::size_t(I.dim());
    std::vector<std::size_t> free;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = i; k < lo.size(); k += n) {
            if (lo[k] < hi[k]) {
                free.push_back(i);
                break;
            }
        }
    }
    return free;
}

/// N different corners of the d-dimensional unit cube (N <= 2^d / 10), a row of 0 and 1 each.
std::vector<std::vector<double>> aux_random_corners(std::size_t N, std::size_t d, Rng &rng) {
    std::vector<std::vector<double>> corners;
    std::set<std::vector<double>> seen;
    while (corners.size() < N) {
        std::vector<double> corner = rng.uniform(d, 0.0, 1.0);
        for (double &x : corner) {
            x = x > 0.5 ? 1.0 : 0.0;
        }
        if (seen.insert(corner).second) {
            corners.push_back(corner);
        }
    }
    return corners;
}

/// The corner of the d-dimensional unit cube at the bits of k.
std::vector<double> aux_corner(std::size_t k, std::size_t d) {
    std::vector<double> corner(d);
    for (std::size_t j = 0; j < d; ++j) {
        corner[j] = double((k >> j) & 1U);
    }
    return corner;
}

/// N extreme points of the d-dimensional unit cube, d >= 1: different corners, and beyond the 2^d
/// corners all of them and random points of the facets.
std::vector<std::vector<double>> aux_unit_points(std::size_t N, std::size_t d, Rng &rng) {
    if (d >= 60 || 10 * N < (std::size_t{1} << d)) {
        return aux_random_corners(N, d, rng);
    }
    // all corners in random order
    const std::size_t corners = std::size_t{1} << d;
    std::vector<std::vector<double>> points;
    for (const std::size_t k : priv_random_subset(corners, std::min(N, corners), rng)) {
        points.push_back(aux_corner(k, d));
    }
    // the rest: a corner with one coordinate drawn between its ends
    while (points.size() < N) {
        const auto k = std::size_t(rng.uniform(0.0, double(corners)));
        const auto side = std::size_t(rng.uniform(0.0, double(d)));
        std::vector<double> point = aux_corner(std::min(k, corners - 1), d);
        point[std::min(side, d - 1)] = rng.uniform(0.0, 1.0);
        points.push_back(point);
    }
    return points;
}

/// num_samples extreme points of the vector interval, as rows (..., num_samples, n).
Tensor aux_extreme(const Interval &I, int64_t num_samples, Rng &rng) {
    const std::vector<std::size_t> free = aux_free_sides(I);
    const auto n = std::size_t(I.dim()), N = std::size_t(num_samples);
    // the position between the bounds, 0 for a side without width
    std::vector<double> weights(N * n, 0.0);
    if (!free.empty()) {
        const std::vector<std::vector<double>> points = aux_unit_points(N, free.size(), rng);
        for (std::size_t k = 0; k < N; ++k) {
            for (std::size_t j = 0; j < free.size(); ++j) {
                weights[k * n + free[j]] = points[k][j];
            }
        }
    }
    const Tensor lo = I.inf().expand_dims(-2), hi = I.sup().expand_dims(-2);
    const Tensor w = Tensor::like(lo, weights, {num_samples, I.dim()});
    // the bounds themselves at 0 and 1, so that an infinite one stays
    const Tensor inner =
        Tensor::where(w.equal(w.full_like(w.shape(), 1.0)), hi, lo + w.multiply(hi - lo));
    return Tensor::where(w.equal(w.zeros_like()), lo, inner);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::rand_point with a type are wrong.
void aux_check_inputs(int64_t num_samples, const std::string &type) {
    priv_check_rand_point(num_samples, type, {"uniform", "gaussian"});
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Interval::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(num_samples, type);
    }

    // 1. extreme points of an interval: its vertices, then its facets
    if (type == "extreme" && elem_rank_ == 1) {
        return aux_extreme(*this, num_samples, rng);
    }
    // 2. normal draws, those outside drawn again
    if (type == "gaussian") {
        return rand_point_gaussian(num_samples, 0.7, rng);
    }
    // 3. points between the bounds
    const Tensor points = rand_point_impl(num_samples, rng);
    // 4. an extreme matrix: every entry at the bound of its half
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
