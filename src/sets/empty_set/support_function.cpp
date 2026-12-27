// support_function - the support function of the empty set
//
// The supremum of d'x over no point is -Inf for every direction.
//
// Syntax:
//           rho = E.support_function(d);
//           rho = E.support_function(d, type);
//
// Inputs:
//           E - the empty set of dimension n
//           d - directions (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - -Inf for each direction, (...)
//
// See also: Interval::support_function

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/empty_set/empty_set.h"

#include <limits>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor EmptySet::support_function_impl(const Tensor &d) const {
    // 1. shape of the directions
    Shape shape = d.shape();
    // 2. batch shape
    shape.pop_back(); // (...), also for n = 0
    // 3. minus infinity
    return d.full_like(shape, -std::numeric_limits<double>::infinity());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
