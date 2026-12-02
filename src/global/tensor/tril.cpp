// tril - the tril of Tensor
//
// Syntax:
//           res = T.tril();
//           res = T.tril(k);
//
// Inputs:
//           k - a int64_t
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Claude Opus 5.5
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

// Kept where j - i <= k.
Tensor Tensor::tril(int64_t k) const {
    const int64_t n = size(-2), m = size(-1);
    const Tensor i = arange_like(n).reshape({n, 1}), j = arange_like(m).reshape({1, m});
    const Tensor keep = (j - i).scalar_op(Binary::less_equal, double(k));
    return where(keep, *this, zeros_like({1}));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
