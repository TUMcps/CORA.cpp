// svd - the reduced singular value decomposition of matrices
//
// A = U diag(s) V^T, k = min(n, m), with orthonormal columns of U and V and the singular values s
// descending. The sign of every column is fixed: the entry of largest magnitude of the column of U
// is positive (a tie takes the first), and the column of V follows, so the factors agree across
// backends up to the rounding of a matrix norm (ops.def). eigen and lean use Eigen's one-sided
// Jacobi SVD, torch libtorch's. A tensor of fewer than two axes raises Error::dimension_mismatch.
//
// Syntax:
//           [U, s, V] = A.svd();
//
// Inputs:
//           A - matrices (..., n, m)
//
// Outputs:
//           U - the left singular vectors as columns (..., n, k)
//           s - the singular values, descending (..., k, 1)
//           V - the right singular vectors as columns (..., m, k)
//
// See also: pinv, matrix_rank, qr, eigh

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_fix_columns.h"
#include "global/tensor/private/priv_require_matrix.h"

#include <array>
#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

std::array<Tensor, 3> Tensor::svd() const {
    // 1. a matrix is needed
    priv_require_matrix(*this, "svd");
    // 2. the backend factors
    const auto [u, s, v] = impl_->svd();
    // 3. the signs of the singular vectors fixed
    const auto [U, V] = priv_fix_columns(Tensor(u), Tensor(v));
    // 4. result
    return {U, Tensor(s), V};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
