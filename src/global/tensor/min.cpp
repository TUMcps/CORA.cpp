// min - the min of Tensor
//
// Syntax:
//           res = T.min(axis);
//           res = T.min(axis, keepdims);
//           res = T.min();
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

Tensor Tensor::min() const { return reshape({numel()}).min(0).reshape({1, 1}); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
