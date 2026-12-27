// rand_point - random points of the whole space
//
// The points are drawn from the standard normal distribution, one coordinate after the other. R^0
// has no points (Error::not_supported). An extreme point has one coordinate at -Inf or Inf, and
// "all" gives the 2^n corners of the interval [-Inf, Inf]^n.
//
// Syntax:
//           p = F.rand_point();
//           p = F.rand_point(num_samples);
//           p = F.rand_point(num_samples, rng);
//           p = F.rand_point(num_samples, type, rng);
//           p = F.rand_point("all");
//
// Inputs:
//           F - the whole space of dimension n >= 1
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - "standard" (default) or "extreme"
//
// Outputs:
//           p - the points (N, n), N = num_samples
//
// See also: center, Interval::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/fullspace/fullspace.h"

#include "cora/global/rng.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor Fullspace::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. R^0 has no points
    if (n_ == 0) {
        CORA_FAIL(Error::not_supported, "sampling of R^0 is not supported");
    }
    // 2. room for the points
    std::vector<double> points(n_ * num_samples);
    // 3. Gaussian
    rng.normal(points.data(), points.size(), 1.0);
    // 4. the points
    return Tensor::from_data(points, {n_, num_samples}).matrix_transpose();
}

Tensor Fullspace::rand_point_type_impl(int64_t num_samples, const std::string &type,
                                       Rng &rng) const {
    // 1. "extreme" is the only other type
    if (type != "extreme") {
        return ContSet::rand_point_type_impl(num_samples, type, rng);
    }
    // 2. standard points as rows
    const Tensor standard = rand_point_impl(num_samples, rng);
    std::vector<double> points = standard.data();
    // 3. one coordinate of each at an infinite end
    for (int64_t k = 0; k < num_samples; ++k) {
        const int64_t i = std::min(n_ - 1, int64_t(rng.uniform(0.0, double(n_))));
        const double end = std::numeric_limits<double>::infinity();
        points[k * n_ + i] = rng.uniform(-1.0, 1.0) > 0 ? end : -end;
    }
    // 4. the points
    return Tensor::like(standard, points, {num_samples, n_});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
