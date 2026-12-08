// argsort - the indices that sort a tensor along an axis
//
// Per line along the axis, the positions of its entries in sorted order. The sort is stable: equal
// entries keep their order, also when descending. The indices are held in the dtype of T and have
// the shape of T. A tensor that needs gradients is detached first, with a warning once per process
// (Error::not_supported under GradientsScope); the backends agree exactly.
//
// Syntax:
//           idx = T.argsort();
//           idx = T.argsort(axis);
//           idx = T.argsort(axis, descending);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           axis - the axis, negative counts from the end; optional, default -1; outside the axes
//             raises Error::wrong_value
//           descending - whether the largest entry comes first; optional, default false
//
// Outputs:
//           idx - the indices (..., n, ...), the shape of T
//
// See also: sort, topk, take_along_axis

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

Tensor Tensor::argsort(int axis, bool descending) const {
    // 1. the axis, counted from the back if negative
    const int a = detail::axis_of(axis, ndim(), "argsort");
    // 2. the backend sorts the indices
    return Tensor(detail::without_gradient(TensorOp::argsort, *this).impl().argsort(a, descending));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
