// unary - the unary of Tensor
//
// Syntax:
//           res = T.unary(op);
//
// Inputs:
//           op - an Unary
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

Tensor Tensor::unary(Unary op) && {
    // 1. an arithmetic operation reuses the tensor if nobody else holds it
    if (op < Unary::isnan) {
        if (Impl *mine = unique(); mine && mine->unary_inplace(op)) {
            return std::move(*this);
        }
    }
    // 2. else it makes a new tensor
    return static_cast<const Tensor &>(*this).unary(op);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
