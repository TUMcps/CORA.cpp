// derived_kron - the kron of derived
//
// Syntax:
//           res = T.derived_kron(A, B);
//
// Inputs:
//           A - a Tensor
//           B - a Tensor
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
#include "global/tensor/private/priv_batch_with.h"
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
