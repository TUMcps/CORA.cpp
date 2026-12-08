// vector_norm - the norm of vectors along an axis, the default of a backend
//
// The 1-norm, the 2-norm or the infinity norm of each line along the axis (Norm::fro is the
// 2-norm). The default is derived::vector_norm; libtorch overrides it with linalg_vector_norm. The
// sums round as the backend's sum does (ops.def: within the rounding of a sum, factor 2).
//
// Syntax:
//           n = T.vector_norm(ord, axis);
//           n = T.vector_norm(ord, axis, keepdims);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           ord - the norm: Tensor::Norm::one, two, inf or fro
//           axis - the axis, negative counts from the end; outside the axes raises
//             Error::wrong_value
//           keepdims - whether the axis stays with size 1; optional, default false
//
// Outputs:
//           n - the norms (...), the shape of T without the axis (size 1 there if keepdims)
//
// See also: matrix_norm, derived_vector_norm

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

Tensor Tensor::vector_norm(Norm ord, int axis, bool keepdims) const {
    // 1. the backend takes the norm along the axis
    return Tensor(impl_->vector_norm(ord, detail::axis_of(axis, ndim(), "vector_norm"), keepdims));
}

Tensor::Ptr Tensor::Impl::vector_norm(Tensor::Norm ord, int axis, bool keepdims) const {
    // 1. the norm from the derived operations
    return derived::vector_norm(Tensor(self()), ord, axis, keepdims).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
