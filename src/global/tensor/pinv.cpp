// pinv - the pseudo-inverse of matrices
//
// With the reduced SVD A = U diag(s) V^T, the matrix V diag(1/s) U^T over the singular values that
// exceed max(n, m) eps times the largest of their matrix, eps the machine epsilon of the dtype; the
// others count as zero (their reciprocal is not formed, so no infinity meets a gradient). The signs
// of U and V cancel. The backends agree up to the rounding of a matrix norm (ops.def).
//
// Syntax:
//           X = A.pinv();
//
// Inputs:
//           A - matrices (..., n, m)
//
// Outputs:
//           X - the pseudo-inverses (..., m, n)
//
// See also: svd, lstsq, inv

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// V diag(1/s) U^T over the singular values above max(n, m) eps max(s).
Tensor Tensor::pinv() const {
    // 1. the singular value decomposition
    const auto [U, S, V] = svd();
    // 2. the singular values below this bound count as zero
    const Tensor bound =
        S.detach().max(-2, true) * (machine_eps(dtype()) * double(std::max(size(-2), size(-1))));
    // 3. the singular values that stay
    const Tensor keep = S.detach().greater(bound);
    // 4. the reciprocal of a kept value only, so that no infinity meets a gradient
    const Tensor inv_s = where(keep, 1.0 / where(keep, S, S.ones_like({1})), S.zeros_like({1}));
    // 5. V S^-1 U'
    return V.multiply(inv_s.matrix_transpose()).matmul(U.matrix_transpose());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
