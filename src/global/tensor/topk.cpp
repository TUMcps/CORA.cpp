// topk - the topk of Tensor
//
// Syntax:
//           res = T.topk(k);
//           res = T.topk(k, axis);
//           res = T.topk(k, axis, largest);
//
// Inputs:
//           k - a int64_t
//           axis - a int
//           largest - a bool
//
// Outputs:
//           res - a std::pair<Tensor, Tensor>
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

std::pair<Tensor, Tensor> Tensor::topk(int64_t k, int axis, bool largest) const {
    // 1. the axis, counted from the back if negative
    const int a = detail::axis_of(axis, ndim(), "topk");
    // 2. k entries at most
    if (k < 0 || k > shape()[a]) {
        CORA_FAIL(Error::wrong_value, "CoraTensor::topk: k = " + std::to_string(k) +
                                          " is outside 0.." + std::to_string(shape()[a]));
    }
    // 3. the backend selects
    const auto [values, indices] = impl_->topk(k, a, largest);
    // 4. result
    return {Tensor(values), Tensor(indices)};
}

std::pair<Tensor::Ptr, Tensor::Ptr> Tensor::Impl::topk(int64_t k, int axis, bool largest) const {
    // 1. the values and indices by sorting
    const auto [values, indices] = derived::topk(Tensor(self()), k, axis, largest);
    // 2. result
    return {values.ptr(), indices.ptr()};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
