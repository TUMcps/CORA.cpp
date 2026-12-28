// support_vector - the corner of an interval that is farthest in a direction
//
// The upper bound of every coordinate with d_i > 0, the lower one with d_i < 0. A coordinate with
// d_i = 0 does not count: it takes the upper bound, or, where this is infinite, the lower one or 0.
// A coordinate of the corner is infinite where the interval is unbounded along d.
//
// Syntax:
//           auto [rho, x, factors] = I.support_vector(d);
//           auto [rho, x, factors] = I.support_vector(d, type);
//
// Inputs:
//           I - an interval of dimension n, or a batch
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the support function value (...)
//           x - the corner (..., n) of I with d'x = rho
//           factors - none
//
// See also: support_function

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"

#include <optional>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SupportVector Interval::support_vector_impl(const Tensor &d) const {
    // 1. the value, which checks the data
    const Tensor rho = support_function_impl(d), zero = d.zeros_like();
    // 2. a finite point of every side, for the coordinates that do not count
    const Tensor lower = Tensor::where(inf_.isfinite(), inf_, inf_.zeros_like());
    const Tensor inside = Tensor::where(sup_.isfinite(), sup_, lower);
    // 3. the bound on the side of the direction
    const Tensor bound = Tensor::where(d.less(zero), inf_, inside);
    // 4. with the value
    return {rho, Tensor::where(d.greater(zero), sup_, bound), std::nullopt};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
