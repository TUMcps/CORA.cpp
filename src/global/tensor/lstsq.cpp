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

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>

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
