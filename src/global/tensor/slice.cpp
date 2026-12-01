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
// Last update:   23-November-2026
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
    const int a = detail::axis_of(axis, ndim(), "slice");
    const int64_t len = shape()[a];
    if (start < 0 || step < 1)
        CORA_FAIL(Error::wrong_value, "CoraTensor::slice: needs start >= 0 and step >= 1");
    start = std::min(start, len);
    return Tensor(impl_->slice(a, start, std::max(start, std::min(stop, len)), step));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
