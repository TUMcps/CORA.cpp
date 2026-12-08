// derived_vector_norm - the portable norm of vectors along an axis: 1, 2 or infinity
//
// The default of Tensor::vector_norm, used by eigen and lean (libtorch calls linalg_vector_norm).
// Norm::one is the sum of the absolute values, Norm::inf the largest absolute value, Norm::two and
// Norm::fro the square root of the sum of the squares.
//
// Syntax:
//           n = derived::vector_norm(x, ord, axis, keepdims);
//
// Inputs:
//           x - a tensor (..., n, ...) of any shape
//           ord - the norm: Tensor::Norm::one, two, inf or fro
//           axis - the axis, already checked
//           keepdims - whether the axis stays with size 1
//
// Outputs:
//           n - the norms, the shape of x without the axis (size 1 there if keepdims)
//
// See also: vector_norm, derived_matrix_norm

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdlib>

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
