// support_vector - the farthest point of the whole space is infinite
//
// No point attains the value Inf: x has the coordinates Inf sign(d_i), and 0 where d_i = 0.
//
// Syntax:
//           auto [rho, x, factors] = F.support_vector(d);
//           auto [rho, x, factors] = F.support_vector(d, type);
//
// Inputs:
//           F - the whole space of dimension n
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - Inf along a nonzero direction, 0 along the zero one, (...)
//           x - the point (..., n), infinite along d
//           factors - none
//
// See also: support_function

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "sets/cont_set/private/priv_direction_bounds.h"

#include <optional>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SupportVector Fullspace::support_vector_impl(const Tensor &d) const {
    // 1. infinite along the direction
    return {support_function_impl(d), priv_infinite_point(d), std::nullopt};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
