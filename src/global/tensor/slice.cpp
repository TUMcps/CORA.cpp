// slice - the slice of Tensor
//
// Syntax:
//           res = T.slice(axis, start, stop);
//           res = T.slice(axis, start, stop, step);
//
// Inputs:
//           axis - a int
//           start - a int64_t
//           stop - a int64_t
//           step - a int64_t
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

Tensor Tensor::slice(int axis, int64_t start, int64_t stop, int64_t step) const {
    // 1. the axis, counted from the back if negative
    const int a = detail::axis_of(axis, ndim(), "slice");
    // 2. the size along the axis
    const int64_t len = shape()[a];
    // 3. the start and the step must be positive
    if (start < 0 || step < 1) {
        CORA_FAIL(Error::wrong_value, "CoraTensor::slice: needs start >= 0 and step >= 1");
    }
    // 4. a start behind the end gives an empty slice
    start = std::min(start, len);
    // 5. the backend slices
    return Tensor(impl_->slice(a, start, std::max(start, std::min(stop, len)), step));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
