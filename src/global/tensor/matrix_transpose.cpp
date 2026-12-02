// matrix_transpose - the matrix_transpose of Tensor
//
// Syntax:
//           res = T.matrix_transpose();
//
// Inputs:
//           -
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_require_matrix.h"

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

Tensor Tensor::matrix_transpose() const {
    // 1. a matrix is needed
    priv_require_matrix(*this, "matrix_transpose");
    // 2. the axes in order
    std::vector<int> axes(static_cast<std::size_t>(ndim()));
    // 3. the identity permutation
    std::iota(axes.begin(), axes.end(), 0);
    // 4. the last two axes swap
    std::swap(axes[ndim() - 1], axes[ndim() - 2]);
    // 5. the backend permutes
    return Tensor(impl().permute_dims(axes));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
