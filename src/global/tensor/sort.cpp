// sort - the entries of a tensor in order along an axis
//
// Each line along the axis ascending, or descending. The sort is stable, so equal entries keep
// their order. libtorch calls its stable sort; eigen and lean take the entries in the order of
// argsort, which keeps the gradient of the values. The backends agree exactly.
//
// Syntax:
//           S = T.sort();
//           S = T.sort(axis);
//           S = T.sort(axis, descending);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           axis - the axis, negative counts from the end; optional, default -1; outside the axes
//             raises Error::wrong_value
//           descending - whether the largest entry comes first; optional, default false
//
// Outputs:
//           S - the sorted tensor (..., n, ...), the shape of T
//
// See also: argsort, topk, derived_sort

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

// sort and topk are stable: equal entries keep their order.
Tensor Tensor::sort(int axis, bool descending) const {
    // 1. the backend sorts along the axis
    return Tensor(impl_->sort(detail::axis_of(axis, ndim(), "sort"), descending));
}

Tensor::Ptr Tensor::Impl::sort(int axis, bool descending) const {
    // 1. the entries in the order of their sorting indices
    return derived::sort(Tensor(self()), axis, descending).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
