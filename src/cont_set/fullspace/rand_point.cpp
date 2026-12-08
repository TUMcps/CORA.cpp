// rand_point - random points of the whole space, as CORA's fullspace.randPoint_
//
// R^0 is Error::not_supported, as in CORA.
//
// Syntax:
//           P = F.rand_point(N, rng);
//
// Inputs:
//           N - number of points
//           rng - random numbers
//
// Outputs:
//           P - N standard normal points as rows (N, n), drawn as CORA's columns (n, N)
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

CORA_FROM_NUMBERS Tensor Fullspace::rand_point_impl(int64_t N, Rng &rng) const {
    // 1. R^0 has no points
    if (n_ == 0) {
        CORA_FAIL(Error::not_supported, "rand_point: sampling of R^0 is not supported");
    }
    // 2. room for the points
    std::vector<double> points(n_ * N);
    // 3. Gaussian
    rng.normal(points.data(), points.size(), 1.0);
    // 4. the points
    return Tensor::from_data(points, {n_, N}).matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
