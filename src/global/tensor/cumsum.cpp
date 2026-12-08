// cumsum - the cumsum of Tensor
//
// Syntax:
//           res = T.cumsum(axis);
//
// Inputs:
//           axis - a int
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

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
