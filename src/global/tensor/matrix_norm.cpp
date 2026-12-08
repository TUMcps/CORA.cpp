// matrix_norm - the norm of matrices, the default of a backend
//
// The default of Tensor::matrix_norm is derived::matrix_norm: the 1-norm, the 2-norm (the largest
// singular value), the infinity norm or the Frobenius norm; libtorch overrides it with
// linalg_matrix_norm. A tensor of fewer than two axes raises Error::dimension_mismatch.
//
// Syntax:
//           n = A.matrix_norm();
//           n = A.matrix_norm(ord);
//
// Inputs:
//           A - matrices (..., n, m)
//           ord - the norm: Tensor::Norm::one, two, inf or fro; optional, default fro
//
// Outputs:
//           n - the norms (..., 1, 1)
//
// See also: derived_matrix_norm, vector_norm

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor::Ptr Tensor::Impl::matrix_norm(Tensor::Norm ord) const {
    // 1. the norm from the derived operations
    return derived::matrix_norm(Tensor(self()), ord).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
