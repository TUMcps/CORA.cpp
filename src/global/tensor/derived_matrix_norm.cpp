// derived_matrix_norm - the matrix_norm of derived
//
// Syntax:
//           res = T.derived_matrix_norm(A, ord);
//
// Inputs:
//           A - a Tensor
//           ord - a Tensor::Norm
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
