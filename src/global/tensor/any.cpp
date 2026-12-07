// any - the any of Tensor
//
// Syntax:
//           res = T.any(axis);
//           res = T.any(axis, keepdims);
//
// Inputs:
//           axis - a int
//           keepdims - a bool
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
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

// Counting the nonzero entries works for an empty axis too.
Tensor Tensor::any(int axis, bool keepdims) const {
    // 1. the operation has no gradient
    const Tensor x = detail::without_gradient(TensorOp::any, *this);
    // 2. some entry is nonzero if the count of nonzero ones is positive
    return x.count_nonzero(axis, keepdims).scalar_op(Binary::greater, 0.0);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
