// binary - the binary of Tensor
//
// Syntax:
//           res = T.binary(op, o);
//
// Inputs:
//           op - a Binary
//           o - a Tensor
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

// Comparisons produce masks, which carry no gradient (a step function's is 0).
Tensor Tensor::binary(Binary op, const Tensor &o) const & {
    detail::check_pair(*this, o, "binary");
    return Tensor(impl_->binary(op, *o.impl_));
}

// The left operand's memory is reused when nobody else holds it.
Tensor Tensor::binary(Binary op, const Tensor &o) && {
    detail::check_pair(*this, o, "binary");
    if (op < Binary::equal)
        if (Impl *mine = unique(); mine && mine->binary_inplace(op, *o.impl_))
            return std::move(*this);
    return static_cast<const Tensor &>(*this).binary(op, o);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
