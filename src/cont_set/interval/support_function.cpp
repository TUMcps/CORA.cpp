// support_function - the support function of a box in a direction
//
// rho(d) = max over x in I of d'x = d'c + |d|' r, with the center c and the half-width r.
//
// Syntax:
//           rho = I.support_function(d);
//
// Inputs:
//           I - a box of dimension n with bounds (batch..., n)
//           d - the direction (..., n)
//
// Outputs:
//           rho - the value of the support function (...)
//
// See also: Zonotope::support_function

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Interval::support_function_impl(const Tensor &d) const {
    // 1. the direction and the box as columns (..., n, 1)
    const Tensor column = d.expand_dims(-1);
    // 2. center and radius as columns
    const Tensor c = center().expand_dims(-1), r = half_width().expand_dims(-1);
    // 3. the support function
    return (column.matrix_transpose().matmul(c) + column.abs().matrix_transpose().matmul(r))
        .squeeze(-1)
        .squeeze(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
