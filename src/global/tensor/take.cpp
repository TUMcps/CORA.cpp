// take - the entries of a tensor at given positions along an axis
//
// Entry j along the axis of the result is entry idx[j] of T along it, the other axes unchanged. The
// indices may repeat. An index outside the axis raises Error::wrong_value. A tensor of indices is
// held in the dtype of T and must share backend and device with it, a detached copy is used so the
// indices carry no gradient; host indices are first made a tensor like T.
//
// Syntax:
//           R = T.take(idx, axis);
//           R = T.take(host_idx, axis);
//           R = T.take(list, axis);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           idx - the positions (k), a 1-D tensor of integer values; another rank raises
//             Error::wrong_value
//           host_idx - the positions as a vector of integers of the host
//           list - the positions as a brace list of integers
//           axis - the axis, negative counts from the end
//
// Outputs:
//           R - the entries (..., k, ...), T with the size k along the axis
//
// See also: take_along_axis, slice, flip

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::take(const Tensor &idx, int axis) const {
    // 1. both are on one backend
    detail::check_pair(*this, idx, "take");
    // 2. the indices are a vector
    if (idx.ndim() != 1) {
        CORA_FAIL(Error::wrong_value, "CoraTensor::take: the indices must be a 1-D tensor");
    }
    // 3. the backend takes the entries
    return Tensor(impl_->take(*idx.detach().impl_, detail::axis_of(axis, ndim(), "take")));
}

// Host indices become a tensor like this one.
Tensor Tensor::take(const std::vector<int64_t> &idx, int axis) const {
    // 1. the indices as numbers
    std::vector<double> values(idx.size());
    // 2. converted one by one
    std::transform(idx.begin(), idx.end(), values.begin(),
                   [](int64_t i) { return static_cast<double>(i); });
    // 3. the entries at the indices
    return take(like(*this, values, {static_cast<int64_t>(idx.size())}), axis);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
