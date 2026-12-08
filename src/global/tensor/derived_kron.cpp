// derived_kron - the portable Kronecker product of two matrices
//
// The default of Tensor::kron, used by every built-in backend: entry (i p + k, j q + l) of the
// product is A(i, j) B(k, l), made by multiplying A as (n, 1, m, 1) with B as (1, p, 1, q) and
// reshaping. The batch axes of A and B broadcast. A tensor of fewer than two axes raises
// Error::dimension_mismatch.
//
// Syntax:
//           K = derived::kron(A, B);
//
// Inputs:
//           A - matrices (..., n, m)
//           B - matrices (..., p, q); its batch broadcasts with that of A
//
// Outputs:
//           K - the Kronecker products (..., n*p, m*q)
//
// See also: kron

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_batch_with.h"
#include "global/tensor/private/priv_require_matrix.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// Each entry is one product a_ij b_kl, at (i p + k, j q + l).
Tensor derived::kron(const Tensor &A, const Tensor &B) {
    // 1. A is a matrix
    priv_require_matrix(A, "kron");
    // 2. B is a matrix
    priv_require_matrix(B, "kron");
    // 3. the sizes of the factors
    const int64_t n = A.size(-2), m = A.size(-1), p = B.size(-2), q = B.size(-1);
    // 4. A with a broadcast axis after each of its axes
    const Tensor a = A.reshape(priv_batch_with(A, 2, {n, 1, m, 1}));
    // 5. B with a broadcast axis before each of its axes
    const Tensor b = B.reshape(priv_batch_with(B, 2, {1, p, 1, q}));
    // 6. every entry of A times every entry of B
    const Tensor big = a.multiply(b);
    // 7. the entries as one matrix
    return big.reshape(priv_batch_with(big, 4, {n * p, m * q}));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
