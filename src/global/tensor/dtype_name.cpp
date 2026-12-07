// dtype_name - the dtype_name of Tensor
//
// Syntax:
//           res = dtype_name(dtype);
//
// Inputs:
//           dtype - a DType
//
// Outputs:
//           res - a char
//
// See also: tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

const char *dtype_name(DType dtype) { return dtype == DType::float32 ? "float32" : "float64"; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
