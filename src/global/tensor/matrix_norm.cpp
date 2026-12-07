// matrix_norm - the matrix_norm of Tensor
//
// Syntax:
//           res = T.matrix_norm();
//           res = T.matrix_norm(ord);
//
// Inputs:
//           ord - a Tensor::Norm
//
// Outputs:
//           res - a Tensor::Ptr
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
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

Tensor::Ptr Tensor::Impl::matrix_norm(Tensor::Norm ord) const {
    // 1. the norm from the derived operations
    return derived::matrix_norm(Tensor(self()), ord).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
