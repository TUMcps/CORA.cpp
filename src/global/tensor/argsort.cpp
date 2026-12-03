// argsort - the argsort of Tensor
//
// Syntax:
//           res = T.argsort();
//           res = T.argsort(axis);
//           res = T.argsort(axis, descending);
//
// Inputs:
//           axis - a int
//           descending - a bool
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

Tensor Tensor::argsort(int axis, bool descending) const {
    // 1. the axis, counted from the back if negative
    const int a = detail::axis_of(axis, ndim(), "argsort");
    // 2. the backend sorts the indices
    return Tensor(detail::without_gradient(TensorOp::argsort, *this).impl().argsort(a, descending));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
