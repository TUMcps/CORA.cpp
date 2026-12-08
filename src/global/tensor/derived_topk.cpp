// derived_topk - the portable k largest or smallest entries: the first k of a stable argsort
//
// The default of Tensor::topk, used by every built-in backend. The k indices come first in the
// sorting order (descending for the largest), so equal entries are taken in index order; the values
// are taken at them, keeping their gradients. k is checked by Tensor::topk.
//
// Syntax:
//           [values, indices] = derived::topk(x, k, axis, largest);
//
// Inputs:
//           x - a tensor (..., n, ...) of any shape
//           k - the number of entries, 0 to n
//           axis - the axis, already checked
//           largest - whether the largest entries are taken, else the smallest
//
// Outputs:
//           values - the k entries (..., k, ...), in sorted order
//           indices - their positions along the axis (..., k, ...), in the dtype of x
//
// See also: topk, derived_sort

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> derived::topk(const Tensor &x, int64_t k, int axis, bool largest) {
    // 1. the indices of the first k in the sorting order
    const Tensor idx = x.detach().argsort(axis, largest).slice(axis, 0, k);
    // 2. the values at the indices, and the indices
    return {x.take_along_axis(idx, axis), idx};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
