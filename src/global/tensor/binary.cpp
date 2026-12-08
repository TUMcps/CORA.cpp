// binary - an elementwise operation of two tensors
//
// The private step behind add, subtract, multiply, divide, pow, maximum, minimum, remainder, atan2
// and the comparisons (a + b, a.add(b), a.less(b), ...): applies the operation entry by entry, the
// shapes broadcast as in NumPy: from the last axis, a size of 1 or a missing leading axis repeats.
// A comparison gives 1 where it holds, else 0, in the dtype of the operands, and carries no
// gradient. If the left operand is an rvalue that nobody else holds, an arithmetic operation (not a
// comparison) overwrites its memory when the backend can. The operands must share backend, device
// and dtype, else Error::wrong_value names both.
//
// Syntax:
//           R = T.binary(op, o);
//
// Inputs:
//           T - the first operand (..., n, m) of any shape
//           op - the operation, one of Tensor::Binary
//           o - the second operand (..., n, m), a shape that broadcasts with T
//
// Outputs:
//           R - the result (..., n, m), the broadcast shape of T and o
//
// See also: scalar_op, unary, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdlib>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

// Comparisons produce masks, which carry no gradient (a step function's is 0).
Tensor Tensor::binary(Binary op, const Tensor &o) const & {
    // 1. both operands are on one backend and broadcast
    detail::check_pair(*this, o, "binary");
    // 2. the backend applies the operation
    return Tensor(impl_->binary(op, *o.impl_));
}

// The left operand's memory is reused when nobody else holds it.
Tensor Tensor::binary(Binary op, const Tensor &o) && {
    // 1. both operands are on one backend and broadcast
    detail::check_pair(*this, o, "binary");
    // 2. an arithmetic operation reuses an operand that nobody else holds
    if (op < Binary::equal) {
        if (Impl *mine = unique(); mine && mine->binary_inplace(op, *o.impl_)) {
            return std::move(*this);
        }
    }
    // 3. else it makes a new tensor
    return static_cast<const Tensor &>(*this).binary(op, o);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
