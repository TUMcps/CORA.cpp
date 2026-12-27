// support_vector - the point of a capsule that is farthest in a direction
//
// The end of the axis on the side of d plus the ball's point along d,
//
//           x = c + g sign(g'd) + r d / |d|_2;
//
// the center of the ball for d = 0.
//
// Syntax:
//           auto [rho, x, factors] = C.support_vector(d);
//           auto [rho, x, factors] = C.support_vector(d, type);
//
// Inputs:
//           C - a capsule of dimension n, or a batch
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the support function value (...)
//           x - the point (..., n) of C with d'x = rho
//           factors - none
//
// See also: support_function

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/cont_set/cont_set.h"
#include "sets/capsule/private/priv.h"

#include <optional>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SupportVector Capsule::support_vector_impl(const Tensor &d) const {
    // 1. the direction as a column, its unit vector (0 for the zero direction)
    const Tensor column = d.expand_dims(-1), length = priv_norm(column);
    const Tensor zero = length.equal(length.zeros_like());
    const Tensor unit = column.divide(Tensor::where(zero, length.ones_like(), length));
    // 2. the end of the axis on the side of the direction
    const Tensor end = gc().multiply(gc().matrix_transpose().matmul(column).sign());
    // 3. the point of the ball around it
    const Tensor x = cc().add(end).add(rc().multiply(unit));
    // 4. with the value
    return {support_function_impl(d), x.squeeze(-1), std::nullopt};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
