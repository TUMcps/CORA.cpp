// reduce - the reduce of Tensor
//
// Syntax:
//           res = T.reduce(op, axis, keepdims);
//
// Inputs:
//           op - a Reduce
//           axis - a int
//           keepdims - a bool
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

Tensor Tensor::reduce(Reduce op, int axis, bool keepdims) const {
    // 1. the axis, counted from the back if negative
    const int a = detail::axis_of(axis, ndim(), "reduce");
    // 2. the index of the extreme has no gradient
    if (op == Reduce::argmax || op == Reduce::argmin) {
        const TensorOp which = op == Reduce::argmax ? TensorOp::argmax : TensorOp::argmin;
        return Tensor(detail::without_gradient(which, *this).impl().reduce(op, a, keepdims));
    }
    // 3. the backend reduces
    return Tensor(impl_->reduce(op, a, keepdims));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
