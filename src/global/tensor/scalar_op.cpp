// scalar_op - an elementwise operation of a tensor and a number, on an rvalue
//
// The overload for a tensor that is about to be discarded: if nobody else holds its memory and the
// operation is arithmetic (add, subtract, multiply, divide, pow, maximum, minimum, remainder,
// atan2) and the backend can, the result is written into that memory; otherwise the const overload
// makes a new tensor, which gives x op s, or s op x with scalar_first, with the number broadcast.
// Comparisons always make a new tensor.
//
// Syntax:
//           R = std::move(T).scalar_op(op, s);
//           R = std::move(T).scalar_op(op, s, scalar_first);
//
// Inputs:
//           T - a tensor of any shape
//           op - the operation, one of Tensor::Binary
//           s - the number to combine with every entry
//           scalar_first - whether the number is the first operand; optional, default false
//
// Outputs:
//           R - the result (...), the shape of T
//
// See also: binary, unary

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

Tensor Tensor::scalar_op(Binary op, double s, bool scalar_first) && {
    // 1. an arithmetic operation reuses the tensor if nobody else holds it
    if (op < Binary::equal) {
        if (Impl *mine = unique(); mine && mine->scalar_inplace(op, s, scalar_first)) {
            return std::move(*this);
        }
    }
    // 2. else it makes a new tensor
    return static_cast<const Tensor &>(*this).scalar_op(op, s, scalar_first);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
