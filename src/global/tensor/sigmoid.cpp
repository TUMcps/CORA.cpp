// sigmoid - the logistic function of each entry
//
// 1 / (1 + e^-x), formed as the reciprocal of one plus the exponential of -x, so a large negative x
// gives 0 and not NaN. The result has the shape of T; the backends agree within 4 ulp (ops.def).
//
// Syntax:
//           S = T.sigmoid();
//
// Inputs:
//           T - a tensor of any shape
//
// Outputs:
//           S - the values in (0, 1), the shape of T
//
// See also: softmax, exp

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
