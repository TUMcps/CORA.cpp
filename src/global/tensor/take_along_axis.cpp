// take_along_axis - the take_along_axis of Tensor
//
// Syntax:
//           res = T.take_along_axis(idx, axis);
//
// Inputs:
//           idx - a Tensor
//           axis - a int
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

Tensor Tensor::take_along_axis(const Tensor &idx, int axis) const {
    // 1. both are on one backend
    detail::check_pair(*this, idx, "take_along_axis");
    // 2. the indices have the rank of the tensor
    if (idx.ndim() != ndim()) {
        CORA_FAIL(Error::wrong_value,
                  "CoraTensor::take_along_axis: the indices need the rank of the tensor");
    }
    // 3. the axis, counted from the back if negative
    const int a = detail::axis_of(axis, ndim(), "take_along_axis");
    // 4. the backend takes the entries
    return Tensor(impl_->take_along_axis(*idx.detach().impl_, a));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
