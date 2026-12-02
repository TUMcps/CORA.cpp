// take - the take of Tensor
//
// Syntax:
//           res = T.take(idx, axis);
//           res = T.take(idx_int64_t, axis);
//           res = T.take(idx_initializer_list<int64_t>, axis);
//
// Inputs:
//           idx - a Tensor
//           axis - a int
//           idx_int64_t - a list of int64_t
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

Tensor Tensor::take(const Tensor &idx, int axis) const {
    detail::check_pair(*this, idx, "take");
    if (idx.ndim() != 1)
        CORA_FAIL(Error::wrong_value, "CoraTensor::take: the indices must be a 1-D tensor");
    return Tensor(impl_->take(*idx.detach().impl_, detail::axis_of(axis, ndim(), "take")));
}

// Host indices become a tensor like this one.
Tensor Tensor::take(const std::vector<int64_t> &idx, int axis) const {
    std::vector<double> values(idx.size());
    std::transform(idx.begin(), idx.end(), values.begin(),
                   [](int64_t i) { return static_cast<double>(i); });
    return take(like(*this, values, {static_cast<int64_t>(idx.size())}), axis);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
