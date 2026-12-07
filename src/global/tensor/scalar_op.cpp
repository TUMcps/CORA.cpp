// scalar_op - the scalar_op of Tensor
//
// Syntax:
//           res = T.scalar_op(op, s);
//           res = T.scalar_op(op, s, scalar_first);
//
// Inputs:
//           op - a Binary
//           s - a double
//           scalar_first - a bool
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

Tensor Tensor::scalar_op(Binary op, double s, bool scalar_first) && {
    // 1. an arithmetic operation reuses the tensor if nobody else holds it
    if (op < Binary::equal) {
        if (Impl *mine = unique(); mine && mine->scalar_inplace(op, s, scalar_first)) {
            return std::move(*this);
        }
    }
    // 2. else it makes a new tensor
    return static_cast<const Tensor &>(*this).scalar_op(op, s, scalar_first);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
