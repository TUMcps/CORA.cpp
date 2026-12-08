// all - whether every entry of a tensor along an axis is nonzero
//
// A mask (1 or 0) per line along the axis: 1 where all of its entries are nonzero, so 1 for an axis
// of size 0. The mask has the dtype of T. A tensor that needs gradients is detached first, with a
// warning once per process (Error::not_supported under GradientsScope); the backends agree exactly.
//
// Syntax:
//           mask = T.all(axis);
//           mask = T.all(axis, keepdims);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           axis - the axis, negative counts from the end; outside the axes raises
//             Error::wrong_value
//           keepdims - whether the axis stays with size 1; optional, default false
//
// Outputs:
//           mask - the flags (...), the shape of T without the axis (size 1 there if keepdims)
//
// See also: any, count_nonzero, tensor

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

Tensor Tensor::all(int axis, bool keepdims) const {
    // 1. the operation has no gradient
    const Tensor x = detail::without_gradient(TensorOp::all, *this);
    // 2. the number of entries along the axis
    const double len = static_cast<double>(size(axis));
    // 3. all entries are nonzero if the count of nonzero ones is that number
    return x.count_nonzero(axis, keepdims).scalar_op(Binary::equal, len);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
