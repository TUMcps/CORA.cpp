// pinv - the pinv of Tensor
//
// Syntax:
//           res = T.pinv();
//
// Inputs:
//           -
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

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

// V diag(1/s) U^T over the singular values above max(n, m) eps max(s).
Tensor Tensor::pinv() const {
    const auto [U, S, V] = svd();
    const Tensor bound =
        S.detach().max(-2, true) * (machine_eps(dtype()) * double(std::max(size(-2), size(-1))));
    const Tensor keep = S.detach().greater(bound);
    // the reciprocal of a kept value only, so that no infinity meets a gradient
    const Tensor inv_s = where(keep, 1.0 / where(keep, S, S.ones_like({1})), S.zeros_like({1}));
    return V.multiply(inv_s.matrix_transpose()).matmul(U.matrix_transpose());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
