// diagonal - the diagonal of Tensor
//
// Syntax:
//           res = T.diagonal();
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

// Entry (i, i) of an (n, m) matrix is entry i (m + 1) of its rows laid end to end.
Tensor Tensor::diagonal() const {
    priv_require_matrix(*this, "diagonal");
    const int64_t n = size(-2), m = size(-1), k = std::min(n, m);
    const Tensor flat = reshape(priv_batch_with(*this, 2, {n * m}));
    return flat.slice(-1, 0, k == 0 ? 0 : (k - 1) * (m + 1) + 1, m + 1)
        .reshape(priv_batch_with(*this, 2, {k, 1}));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
