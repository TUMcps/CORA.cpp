// support_vector - the point of a zonotope that is farthest in a direction
//
// Every generator counts with the sign of its product with the direction,
//
//           x = c + sum_j s_j g_j,  s_j = sign(g_j'd),
//
// and a generator orthogonal to d with 0.
//
// Syntax:
//           auto [rho, x, factors] = Z.support_vector(d);
//           auto [rho, x, factors] = Z.support_vector(d, type);
//
// Inputs:
//           Z - a zonotope of dimension n, or a batch
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the support function value (...)
//           x - the point (..., n) of Z with d'x = rho
//           factors - the factors s (..., m) of the generators
//
// See also: support_function

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SupportVector Zonotope::support_vector_impl(const Tensor &d) const {
    // 1. the sign of every generator along the direction, (..., m, 1)
    const Tensor factors = G_.matmul(d.expand_dims(-1)).sign();
    // 2. the center and the generators with these factors
    const Tensor x = c_ + G_.matrix_transpose().matmul(factors).squeeze(-1);
    // 3. with the value
    return {support_function_impl(d), x, factors.squeeze(-1)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
