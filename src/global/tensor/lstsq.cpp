// lstsq - the least-squares solution of A X = B
//
// With the reduced decomposition A = Q R, solves R X = Q^T B, which minimizes ||A X - B|| for A of
// full column rank (n >= m; for n < m, R is not square and solve raises Error::dimension_mismatch).
// The sums are those of qr, solve and matmul.
//
// Syntax:
//           X = A.lstsq(B);
//
// Inputs:
//           A - matrices (..., n, m) of full column rank
//           B - right-hand sides (..., n, k)
//
// Outputs:
//           X - the solutions (..., m, k)
//
// See also: qr, solve, pinv

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// With A = Q R (R square for full column rank): R x = Q^T B.
Tensor Tensor::lstsq(const Tensor &B) const {
    // 1. the QR decomposition
    const auto [Q, R] = qr();
    // 2. solve R x = Q' B
    return R.solve(Q.matrix_transpose().matmul(B));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
