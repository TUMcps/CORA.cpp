// eigh - the eigenvalues and eigenvectors of symmetric matrices
//
// A = V diag(w) V^T, the eigenvalues w ascending. Only the lower triangle of A is read. The sign of
// every eigenvector is fixed: its entry of largest magnitude is positive (a tie takes the first),
// so the result agrees across backends up to the rounding of a matrix norm (ops.def). Eigen's
// solver is used on eigen and lean, libtorch's on torch. A tensor of fewer than two axes raises
// Error::dimension_mismatch, and eigen and lean raise it for a matrix that is not square too.
//
// Syntax:
//           [w, V] = A.eigh();
//
// Inputs:
//           A - symmetric matrices (..., n, n)
//
// Outputs:
//           w - the eigenvalues, ascending (..., n, 1)
//           V - the eigenvectors as columns (..., n, n)
//
// See also: svd, qr

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_fix_columns.h"
#include "global/tensor/private/priv_require_matrix.h"

#include <cmath>
#include <cstdlib>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> Tensor::eigh() const {
    // 1. a matrix is needed
    priv_require_matrix(*this, "eigh");
    // 2. the eigenvalues and eigenvectors by the backend
    const auto [w, v] = impl_->eigh();
    // 3. the eigenvectors as a tensor
    const Tensor V(v);
    // 4. the eigenvectors with the sign fixed
    return {Tensor(w), priv_fix_columns(V, V).first};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
