// center - the center of the empty set
//
// No point is the center: the result is NaN in every coordinate, as for the empty interval.
//
// Syntax:
//           c = E.center();
//
// Inputs:
//           E - the empty set of dimension n
//
// Outputs:
//           c - NaN, center (n)
//
// See also: Interval::center, rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <limits>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor EmptySet::center_impl() const {
    // 1. dimension
    const std::size_t n = static_cast<std::size_t>(n_);
    // 2. NaN, no center
    return Tensor::from_data(std::vector<double>(n, std::numeric_limits<double>::quiet_NaN()),
                             {n_});
}


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
