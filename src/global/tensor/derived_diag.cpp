// derived_diag - the diag of derived
//
// Syntax:
//           res = T.derived_diag(v);
//
// Inputs:
//           v - a Tensor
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

// The column's entries where row and column agree, zeros elsewhere.
Tensor derived::diag(const Tensor &v) {
    // 1. the size of the diagonal
    const int64_t n = v.size(-2);
    // 2. the vector on the diagonal, zeros elsewhere
    return Tensor::where(v.eye_like(n), v, v.zeros_like({1}));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
