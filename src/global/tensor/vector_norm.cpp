// vector_norm - the vector_norm of Tensor
//
// Syntax:
//           res = T.vector_norm(ord, axis);
//           res = T.vector_norm(ord, axis, keepdims);
//
// Inputs:
//           ord - a Norm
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

Tensor Tensor::vector_norm(Norm ord, int axis, bool keepdims) const {
    // 1. the backend takes the norm along the axis
    return Tensor(impl_->vector_norm(ord, detail::axis_of(axis, ndim(), "vector_norm"), keepdims));
}

Tensor::Ptr Tensor::Impl::vector_norm(Tensor::Norm ord, int axis, bool keepdims) const {
    // 1. the norm from the derived operations
    return derived::vector_norm(Tensor(self()), ord, axis, keepdims).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
