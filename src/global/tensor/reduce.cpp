// reduce - the reduction of a tensor along an axis
//
// The private step behind sum, prod, max, min, argmax and argmin: each line along the axis becomes
// one entry. argmax and argmin give the position of the first largest or smallest entry, held in
// the dtype of T, and have no gradient: a tensor that needs gradients is detached first, with a
// warning once per process (Error::not_supported under GradientsScope). The sums of sum and prod
// round as the backend does (lean: nested to the right as in the CORALean oracle; ops.def); the
// others agree exactly.
//
// Syntax:
//           R = T.reduce(op, axis, keepdims);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           op - the reduction, one of Tensor::Reduce
//           axis - the axis, negative counts from the end; outside the axes raises
//             Error::wrong_value
//           keepdims - whether the axis stays with size 1
//
// Outputs:
//           R - the reduced tensor (...), the shape of T without the axis (size 1 there if
//             keepdims)
//
// See also: sum, max, argmax, cumsum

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

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::reduce(Reduce op, int axis, bool keepdims) const {
    // 1. the axis, counted from the back if negative
    const int a = detail::axis_of(axis, ndim(), "reduce");
    // 2. the index of the extreme has no gradient
    if (op == Reduce::argmax || op == Reduce::argmin) {
        const TensorOp which = op == Reduce::argmax ? TensorOp::argmax : TensorOp::argmin;
        return Tensor(detail::without_gradient(which, *this).impl().reduce(op, a, keepdims));
    }
    // 3. the backend reduces
    return Tensor(impl_->reduce(op, a, keepdims));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
