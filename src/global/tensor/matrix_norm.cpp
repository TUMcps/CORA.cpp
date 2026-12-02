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

Tensor::Ptr Tensor::Impl::matrix_norm(Tensor::Norm ord) const {
    // 1. the norm from the derived operations
    return derived::matrix_norm(Tensor(self()), ord).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
