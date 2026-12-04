// derived_topk - the topk of derived
//
// Syntax:
//           res = T.derived_topk(x, k, axis, largest);
//
// Inputs:
//           x - a Tensor
//           k - a int64_t
//           axis - a int
//           largest - a bool
//
// Outputs:
//           res - a std::pair<Tensor, Tensor>
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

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

std::pair<Tensor, Tensor> derived::topk(const Tensor &x, int64_t k, int axis, bool largest) {
    // 1. the indices of the first k in the sorting order
    const Tensor idx = x.detach().argsort(axis, largest).slice(axis, 0, k);
    // 2. the values at the indices, and the indices
    return {x.take_along_axis(idx, axis), idx};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
