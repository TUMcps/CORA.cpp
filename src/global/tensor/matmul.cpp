// matmul - the matmul of Tensor
//
// Syntax:
//           res = T.matmul(o);
//
// Inputs:
//           o - a Tensor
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

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::matmul(const Tensor &o) const {
    // 1. both operands are on one backend
    detail::check_pair(*this, o, "matmul");
    // 2. the backend multiplies
    return Tensor(impl_->matmul(*o.impl_));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
