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
// Last update:   23-November-2026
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
    if (op < Binary::equal)
        if (Impl *mine = unique(); mine && mine->scalar_inplace(op, s, scalar_first))
            return std::move(*this);
    return static_cast<const Tensor &>(*this).scalar_op(op, s, scalar_first);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
