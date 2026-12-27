// rand_point - random points of the empty set
//
// The set has no point to draw: the result has no row.
//
// Syntax:
//           p = E.rand_point();
//           p = E.rand_point(num_samples);
//           p = E.rand_point(num_samples, rng);
//           p = E.rand_point(num_samples, type, rng);
//           p = E.rand_point("all");
//
// Inputs:
//           E - the empty set of dimension n
//           num_samples - the number of points; ignored, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - "standard" (default) or "extreme"
//
// Outputs:
//           p - no point, (0, n)
//
// See also: center, Interval::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/empty_set/empty_set.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor EmptySet::rand_point_impl(int64_t, Rng &) const {
    // 1. no points
    return Tensor::zeros({0, n_});
}

Tensor EmptySet::rand_point_type_impl(int64_t num_samples, const std::string &type,
                                      Rng &rng) const {
    // 1. "extreme" is the only other type
    if (type != "extreme") {
        return ContSet::rand_point_type_impl(num_samples, type, rng); // fails: no such type
    }
    // 2. no points either
    return rand_point_impl(num_samples, rng);
}

CORA_FROM_NUMBERS Tensor EmptySet::rand_point_all_impl() const {
    // 1. no points
    return Tensor::zeros({0, n_});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
