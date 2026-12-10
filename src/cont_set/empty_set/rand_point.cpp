// rand_point - random points of the empty set
//
// The set has no point to draw: the result has no row.
//
// Syntax:
//           p = E.rand_point();
//           p = E.rand_point(num_samples);
//           p = E.rand_point(num_samples, rng);
//
// Inputs:
//           E - the empty set of dimension n
//           num_samples - the number of points; ignored, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//
// Outputs:
//           p - no point, (0, n)
//
// See also: center, Interval::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor EmptySet::rand_point_impl(int64_t, Rng &) const {
    // 1. no points
    return Tensor::zeros({0, n_});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
