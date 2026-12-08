// topk - the k largest or smallest entries along an axis
//
// Per line, the first k entries in sorted order (descending for the largest) and their positions.
// The order is stable, so equal entries are taken in index order. k outside 0 to the size of the
// axis raises Error::wrong_value. The indices are held in the dtype of T; the backends agree
// exactly.
//
// Syntax:
//           [values, indices] = T.topk(k);
//           [values, indices] = T.topk(k, axis);
//           [values, indices] = T.topk(k, axis, largest);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           k - the number of entries, 0 to n
//           axis - the axis, negative counts from the end; optional, default -1
//           largest - whether the largest entries are taken, else the smallest; optional, default
//             true
//
// Outputs:
//           values - the k entries (..., k, ...), sorted
//           indices - their positions along the axis (..., k, ...)
//
// See also: sort, argsort, derived_topk

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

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
