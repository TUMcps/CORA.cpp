// support_function - the support function of an interval in a direction
//
// rho(d) = max over x in I of d'x = d'c + |d|' r, with the center c and the half-width r. An
// interval with an infinite bound has no center: there rho(d) is the sum of d_i * sup_i for d_i > 0
// and d_i * inf_i for d_i < 0, the coordinates with d_i = 0 do not count (so [0, inf] has the value
// inf in direction 1, 0 in direction -1 and 0 in direction 0). A bounded interval keeps the formula
// above.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           rho = I.support_function(d);
//           rho = I.support_function(d, type);
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n)
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the value of the support function (...)
//
// See also: Zonotope::support_function

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "sets/cont_set/private/priv_check_data.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bound that counts in each coordinate, d_i * sup_i, d_i * inf_i, or 0 where d_i = 0, summed.
Tensor aux_bound_sum(const Tensor &inf, const Tensor &sup, const Tensor &d) {
    const Tensor zero = d.zeros_like();
    const Tensor upper = Tensor::where(d.greater(zero), d.multiply(sup), zero);
    const Tensor lower = Tensor::where(d.less(zero), d.multiply(inf), zero);
    return (upper + lower).sum(-1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Interval::support_function_impl(const Tensor &d) const {
    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_points(d);
    // 2. the direction and the interval as columns (..., n, 1)
    const Tensor column = d.expand_dims(-1);
    // 3. center and radius as columns
    const Tensor c = center().expand_dims(-1), r = half_width().expand_dims(-1);
    // 4. the support function of an interval with center
    const Tensor rho =
        (column.matrix_transpose().matmul(c) + column.abs().matrix_transpose().matmul(r))
            .squeeze(-1)
            .squeeze(-1);
    // 5. a bounded batch is done
    if (is_bounded_impl()) {
        return rho;
    }
    // 6. the members with an infinite bound sum their bounds, the others keep the center formula
    const Tensor finite = inf_.isfinite().multiply(sup_.isfinite()).all(-1);
    return Tensor::where(finite, rho, aux_bound_sum(inf_, sup_, d));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
