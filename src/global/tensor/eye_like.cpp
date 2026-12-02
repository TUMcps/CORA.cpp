// eye_like - the eye_like of Tensor
//
// Syntax:
//           res = T.eye_like(n);
//           res = T.eye_like();
//
// Inputs:
//           n - a int64_t
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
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

// One where the row index equals the column index.
Tensor Tensor::eye_like(int64_t n) const {
    // 1. the indices 0 .. n-1
    const Tensor i = arange_like(n);
    // 2. the entries are one where the row index equals the column index
    return i.reshape({n, 1}).equal(i.reshape({1, n}));
}

// The identity of the last two axes, repeated over the batch.
Tensor Tensor::eye_like() const {
    // 1. the size of the matrix
    const int64_t n = size(-2), m = size(-1);
    // 2. one on the diagonal
    const Tensor eye = arange_like(n).reshape({n, 1}).equal(arange_like(m).reshape({1, m}));
    // 3. the same for each batch member
    return eye.broadcast_to(shape());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
