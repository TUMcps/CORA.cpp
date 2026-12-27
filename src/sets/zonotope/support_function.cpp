// support_function - the support function of a zonotope
//
// Syntax:
//           rho = Z.support_function(d);
//           rho = Z.support_function(d, type);
//
// Inputs:
//           Z - a zonotope of dimension n
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the largest value of d'x over Z, d'c + sum_j |d'G_j| (...)
//
// See also: Interval::support_function, Specification::check

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::support_function_impl(const Tensor &d) const {
    // 1. the direction as a column
    const Tensor column = d.expand_dims(-1);
    // 2. sum_j |g_j' d|
    const Tensor spread = G_.matmul(column).abs_sum_rows();
    // 3. c'd plus the spread: (..., 1, 1)
    const Tensor value = c_.expand_dims(-2).matmul(column) + spread;
    // 4. the batch shape
    Shape batch = value.shape();
    // 5. drop the trailing 1 of the row
    batch.pop_back();
    // 6. drop the trailing 1 of the column
    batch.pop_back();
    // 7. one reshape: the hot path of the halfspace checks
    return value.reshape(batch);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
