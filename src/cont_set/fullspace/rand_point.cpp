// rand_point - random points of the whole space
//
// The points are drawn from the standard normal distribution, one coordinate after the other. R^0
// has no points (Error::not_supported).
//
// Syntax:
//           p = F.rand_point();
//           p = F.rand_point(num_samples);
//           p = F.rand_point(num_samples, rng);
//
// Inputs:
//           F - the whole space of dimension n >= 1
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//
// Outputs:
//           p - the points (N, n), N = num_samples
//
// See also: center, Interval::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include "cora/global/rng.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor Fullspace::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. R^0 has no points
    if (n_ == 0) {
        CORA_FAIL(Error::not_supported, "rand_point: sampling of R^0 is not supported");
    }
    // 2. room for the points
    std::vector<double> points(n_ * num_samples);
    // 3. Gaussian
    rng.normal(points.data(), points.size(), 1.0);
    // 4. the points
    return Tensor::from_data(points, {n_, num_samples}).matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
