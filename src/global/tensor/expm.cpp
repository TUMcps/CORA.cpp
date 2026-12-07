// expm - the expm of Tensor
//
// Syntax:
//           res = T.expm();
//
// Inputs:
//           -
//
// Outputs:
//           res - a Tensor::Ptr
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor::Ptr Tensor::Impl::expm() const { return derived::expm(Tensor(self())).ptr(); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
