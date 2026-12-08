// cumsum - the running sum of a tensor along an axis
//
// Entry i of each line along the axis is the sum of its entries 0 to i. The result has the shape of
// T. On the lean backend the sums nest to the right as in the CORALean oracle; eigen and libtorch
// agree with it up to the rounding of a sum (ops.def).
//
// Syntax:
//           S = T.cumsum(axis);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           axis - the axis, negative counts from the end; outside the axes raises
//             Error::wrong_value
//
// Outputs:
//           S - the running sums (..., n, ...), the shape of T
//
// See also: sum, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::cumsum(int axis) const {
    // 1. the backend sums along the axis
    return Tensor(impl_->cumsum(detail::axis_of(axis, ndim(), "cumsum")));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
