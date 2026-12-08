// unary - an elementwise function of a tensor, on an rvalue
//
// The overload for a tensor that is about to be discarded: for a function that is not a test
// (negative to atanh), if nobody else holds the memory and the backend can, the result is written
// into it; otherwise the const overload makes a new tensor. The tests (isnan, isinf, isfinite)
// always make a new tensor: 1 where they hold, else 0, without gradient.
//
// Syntax:
//           R = std::move(T).unary(op);
//
// Inputs:
//           T - a tensor of any shape
//           op - the function, one of Tensor::Unary
//
// Outputs:
//           R - the values (...), the shape of T
//
// See also: binary, scalar_op

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::unary(Unary op) && {
    // 1. an arithmetic operation reuses the tensor if nobody else holds it
    if (op < Unary::isnan) {
        if (Impl *mine = unique(); mine && mine->unary_inplace(op)) {
            return std::move(*this);
        }
    }
    // 2. else it makes a new tensor
    return static_cast<const Tensor &>(*this).unary(op);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
