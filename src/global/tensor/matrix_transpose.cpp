// matrix_transpose - the transpose of matrices
//
// Swaps the last two axes; the batch axes stay. A tensor of fewer than two axes raises
// Error::dimension_mismatch.
//
// Syntax:
//           At = A.matrix_transpose();
//
// Inputs:
//           A - matrices (..., n, m)
//
// Outputs:
//           At - the transposed matrices (..., m, n)
//
// See also: permute_dims, matmul

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_require_matrix.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <vector>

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
