// flip - the flip of Tensor
//
// Syntax:
//           res = T.flip(axis);
//
// Inputs:
//           axis - a int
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

// The indices n-1, ..., 0.
Tensor Tensor::flip(int axis) const {
    // 1. the size along the axis
    const int64_t n = size(axis);
    // 2. the entries in the order n-1 .. 0
    return take(arange_like(n).scalar_op(Binary::subtract, double(n - 1), true), axis);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
