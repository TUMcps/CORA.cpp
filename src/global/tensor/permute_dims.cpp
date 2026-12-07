// permute_dims - the permute_dims of Tensor
//
// Syntax:
//           res = T.permute_dims(axes);
//
// Inputs:
//           axes - a std::vector<int>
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

Tensor Tensor::permute_dims(const std::vector<int> &axes) const {
    // 1. the axes without negative ones
    std::vector<int> normal;
    // 2. the axes seen so far
    std::vector<bool> seen(ndim(), false);
    // 3. every axis may appear once
    for (const int a : axes) {
        const int n = detail::axis_of(a, ndim(), "permute_dims");
        if (seen[n]) {
            CORA_FAIL(Error::wrong_value, "CoraTensor::permute_dims: an axis twice");
        }
        seen[n] = true;
        normal.push_back(n);
    }
    // 4. every axis must be named
    if (static_cast<int64_t>(normal.size()) != ndim()) {
        CORA_FAIL(Error::wrong_value, "CoraTensor::permute_dims: name every axis once");
    }
    // 5. the backend permutes
    return Tensor(impl_->permute_dims(normal));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
