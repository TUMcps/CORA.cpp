// sigmoid - the sigmoid of Tensor
//
// Syntax:
//           res = T.sigmoid();
//
// Inputs:
//           -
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

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::sigmoid() const {
    // 1. 1 / (1 + exp(-x))
    return negative().exp().scalar_op(Binary::add, 1.0).scalar_op(Binary::divide, 1.0, true);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
