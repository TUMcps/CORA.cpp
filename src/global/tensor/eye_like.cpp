// eye_like - the identity matrix, in the type and on the device of a tensor
//
// An identity is 1 where the row index equals the column index, else 0, held as the dtype and on
// the backend and device of the tensor it is made like.
//
// Syntax:
//           I = T.eye_like(n);
//           I = T.eye_like();
//
// Inputs:
//           T - a tensor of any shape; with no size given, its last two axes (..., n, m) decide
//           n - the size of the identity
//
// Outputs:
//           I - the identity (n, n), or one identity (..., n, m) per matrix of T, a rectangular one
//             with ones on the diagonal
//
// See also: zeros_like, diag, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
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

// One where the row index equals the column index.
Tensor Tensor::eye_like(int64_t n) const {
    // 1. the indices 0 .. n-1
    const Tensor i = arange_like(n);
    // 2. the entries are one where the row index equals the column index
    return i.reshape({n, 1}).equal(i.reshape({1, n}));
}

// The identity of the last two axes, repeated over the batch.
Tensor Tensor::eye_like() const {
    // 1. the size of the matrix
    const int64_t n = size(-2), m = size(-1);
    // 2. one on the diagonal
    const Tensor eye = arange_like(n).reshape({n, 1}).equal(arange_like(m).reshape({1, m}));
    // 3. the same for each batch member
    return eye.broadcast_to(shape());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
