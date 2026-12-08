// permute_dims - a tensor with its axes in another order
//
// Axis i of the result is axis axes[i] of T: the shape is permuted, and entry (i0, i1, ...) of the
// result is that of T at the indices put back in their places. Every axis is named exactly once;
// negative axes count from the end. A missing, repeated or nonexistent axis raises
// Error::wrong_value. The backends agree exactly.
//
// Syntax:
//           P = T.permute_dims(axes);
//
// Inputs:
//           T - a tensor (n0, n1, ...) of any shape
//           axes - the axes of T in the order of the result, as many as T has
//
// Outputs:
//           P - the permuted tensor (...): axis i of P is axis axes[i] of T
//
// See also: matrix_transpose, reshape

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
#include <vector>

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
