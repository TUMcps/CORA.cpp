// softmax - the softmax of Tensor
//
// Syntax:
//           res = T.softmax(axis);
//
// Inputs:
//           axis - a int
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

// Shifted by the (detached) maximum, which cancels in the quotient.
Tensor Tensor::softmax(int axis) const {
    // 1. the exponentials, shifted by the maximum for stability
    const Tensor e = (*this - detach().max(axis, true)).exp();
    // 2. the exponentials relative to their sum
    return e.divide(e.sum(axis, true));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
