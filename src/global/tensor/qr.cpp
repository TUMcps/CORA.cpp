// qr - the reduced QR decomposition of matrices
//
// A = Q R with orthonormal columns of Q and R upper triangular, k = min(n, m). The signs are fixed:
// every column of Q is flipped with its row of R where the diagonal entry of R is negative, so
// diag(R) is nonnegative and the factors agree across backends up to the rounding of a matrix norm
// (ops.def). A tensor of fewer than two axes raises Error::dimension_mismatch.
//
// Syntax:
//           [Q, R] = A.qr();
//
// Inputs:
//           A - matrices (..., n, m)
//
// Outputs:
//           Q - the orthonormal factors (..., n, k)
//           R - the triangular factors (..., k, m)
//
// See also: lstsq, svd, solve

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_flip_signs.h"
#include "global/tensor/private/priv_require_matrix.h"

#include <cmath>
#include <cstdlib>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

// The backend's factors, with the signs that make diag(R) nonnegative.
std::pair<Tensor, Tensor> Tensor::qr() const {
    // 1. a matrix is needed
    priv_require_matrix(*this, "qr");
    // 2. the backend factors
    const auto [q, r] = impl_->qr();
    // 3. the factors as tensors
    const Tensor Q(q), R(r);
    // 4. the signs that make the diagonal of R nonnegative
    const Tensor s = priv_flip_signs(R.detach().diagonal()); // (..., k, 1)
    // 5. the factors with the signs applied
    return {Q.multiply(s.matrix_transpose()), R.multiply(s)};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
