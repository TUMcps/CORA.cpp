// flip - a tensor reversed along an axis
//
// Entry i of each line along the axis becomes entry n - 1 - i. The result has the shape of T.
//
// Syntax:
//           F = T.flip(axis);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           axis - the axis, negative counts from the end; outside the axes raises
//             Error::wrong_value
//
// Outputs:
//           F - the reversed tensor (..., n, ...), the shape of T
//
// See also: tile, take

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// The indices n-1, ..., 0.
Tensor Tensor::flip(int axis) const {
    // 1. the size along the axis
    const int64_t n = size(axis);
    // 2. the entries in the order n-1 .. 0
    return take(arange_like(n).scalar_op(Binary::subtract, double(n - 1), true), axis);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
