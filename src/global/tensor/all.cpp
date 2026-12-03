// all - the all of Tensor
//
// Syntax:
//           res = T.all(axis);
//           res = T.all(axis, keepdims);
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
