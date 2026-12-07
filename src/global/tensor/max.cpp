// max - the max of Tensor
//
// Syntax:
//           res = T.max(axis);
//           res = T.max(axis, keepdims);
//           res = T.max();
//
// Inputs:
//           axis - an integer
//           keepdims - a flag
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::max() const { return reshape({numel()}).max(0).reshape({1, 1}); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
