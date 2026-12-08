// derived_matrix_norm - the portable norm of matrices: 1, 2, infinity or Frobenius
//
// The default of Tensor::matrix_norm, used by eigen and lean (libtorch calls linalg_matrix_norm).
// Norm::one is the largest column sum of the absolute values, Norm::inf the largest row sum,
// Norm::fro the square root of the sum of the squares, Norm::two the largest singular value (by
// svd). A tensor of fewer than two axes raises Error::dimension_mismatch.
//
// Syntax:
//           n = derived::matrix_norm(A, ord);
//
// Inputs:
//           A - matrices (..., n, m)
//           ord - the norm: Tensor::Norm::one, two, inf or fro
//
// Outputs:
//           n - the norms (..., 1, 1)
//
// See also: matrix_norm, derived_vector_norm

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

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// 1: the largest column sum of |A|; inf: the largest row sum; 2: the largest singular value.
Tensor derived::matrix_norm(const Tensor &A, Tensor::Norm ord) {
    // 1. A is a matrix
    priv_require_matrix(A, "matrix_norm");
    // 2. the norm by its order
    switch (ord) {
    case Tensor::Norm::one:
        return A.abs().sum(-2, true).max(-1, true);
    case Tensor::Norm::inf:
        return A.abs().sum(-1, true).max(-2, true);
    case Tensor::Norm::fro:
        return A.square().sum(-1, true).sum(-2, true).sqrt();
    case Tensor::Norm::two:
        return A.svd()[1].max(-2, true);
    }
    // 3. other orders are unknown
    CORA_FAIL(Error::wrong_value, "CoraTensor::matrix_norm: unknown norm");
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
