// qr - the qr of Tensor
//
// Syntax:
//           res = T.qr();
//
// Inputs:
//           -
//
// Outputs:
//           res - a std::pair<Tensor, Tensor>
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_flip_signs.h"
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
