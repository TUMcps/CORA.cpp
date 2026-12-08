// softmax - the normalized exponentials along an axis
//
// e^x / sum(e^x) over each line along the axis. The exponents are shifted by the largest entry of
// the line, which cancels in the quotient and keeps the exponentials finite; the shift is detached,
// so the gradient is that of the quotient. The result has the shape of T and sums to 1 along the
// axis; the backends agree within 8 ulp (ops.def).
//
// Syntax:
//           S = T.softmax(axis);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           axis - the axis, negative counts from the end; outside the axes raises
//             Error::wrong_value
//
// Outputs:
//           S - the probabilities (..., n, ...), the shape of T
//
// See also: sigmoid, exp, sum

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// Shifted by the (detached) maximum, which cancels in the quotient.
Tensor Tensor::softmax(int axis) const {
    // 1. the exponentials, shifted by the maximum for stability
    const Tensor e = (*this - detach().max(axis, true)).exp();
    // 2. the exponentials relative to their sum
    return e.divide(e.sum(axis, true));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
