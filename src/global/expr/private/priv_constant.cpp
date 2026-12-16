// priv_constant - a constant tensor of the shape and backend of another
//
// The constant of a state, or a 1x1 constant without one.
//
// Syntax:
//           Tensor c = priv_constant(like, value);
//
// Inputs:
//           like - the tensor whose shape and backend the constant follows (...), or undefined
//           value - the value of every entry
//
// Outputs:
//           c - the constant (...), of the shape of like, else (1, 1)
//
// See also: priv_constant.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_constant.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// A tensor of the shape and backend of `like` filled with `value`; without `like` (a constant
/// with no state to follow), a 1x1 one on the current backend.
CORA_FROM_NUMBERS Tensor priv_constant(const Tensor &like, double value) {
    // 1. no state to follow: a 1x1 constant on the current backend
    if (!like.defined()) {
        return Tensor::from_data({value}, {1, 1});
    }
    // 2. the constant of the shape and backend of `like`
    return like.full_like(like.shape(), value);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
