// derived_vector_norm - the vector_norm of derived
//
// Syntax:
//           res = T.derived_vector_norm(x, ord, axis, keepdims);
//
// Inputs:
//           x - a Tensor
//           ord - a Tensor::Norm
//           axis - a int
//           keepdims - a bool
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

// 1: the sum of |x|; inf: the largest |x|; 2 and fro: the square root of the sum of squares.
Tensor derived::vector_norm(const Tensor &x, Tensor::Norm ord, int axis, bool keepdims) {
    // 1. the norm by its order
    switch (ord) {
    case Tensor::Norm::one:
        return x.abs().sum(axis, keepdims);
    case Tensor::Norm::inf:
        return x.abs().max(axis, keepdims);
    case Tensor::Norm::two:
    case Tensor::Norm::fro:
        return x.square().sum(axis, keepdims).sqrt();
    }
    // 2. other orders are unknown
    CORA_FAIL(Error::wrong_value, "CoraTensor::vector_norm: unknown norm");
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
