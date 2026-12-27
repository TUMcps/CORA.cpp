// support_vector - the empty set has no farthest point
//
// The value is -Inf, and the point is NaN: there is none.
//
// Syntax:
//           auto [rho, x, factors] = O.support_vector(d);
//           auto [rho, x, factors] = O.support_vector(d, type);
//
// Inputs:
//           O - the empty set of dimension n
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - -Inf for each direction, (...)
//           x - NaN (..., n)
//           factors - none
//
// See also: support_function

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/empty_set/empty_set.h"

#include <optional>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SupportVector EmptySet::support_vector_impl(const Tensor &d) const {
    // 1. the value -Inf, for which the caller marks the point as none
    return {support_function_impl(d), d.zeros_like(), std::nullopt};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
