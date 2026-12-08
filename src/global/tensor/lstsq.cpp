// lstsq - the lstsq of Tensor
//
// Syntax:
//           res = T.lstsq(B);
//
// Inputs:
//           B - a Tensor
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

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// With A = Q R (R square for full column rank): R x = Q^T B.
Tensor Tensor::lstsq(const Tensor &B) const {
    // 1. the QR decomposition
    const auto [Q, R] = qr();
    // 2. solve R x = Q' B
    return R.solve(Q.matrix_transpose().matmul(B));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
