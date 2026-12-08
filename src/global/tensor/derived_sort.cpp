// derived_sort - the portable sort: the entries in the order of a stable argsort
//
// The default of Tensor::sort, used by eigen and lean (libtorch calls its stable sort). The order
// is found on the detached values, so the sorted values keep their gradients; equal entries keep
// their order.
//
// Syntax:
//           S = derived::sort(x, axis, descending);
//
// Inputs:
//           x - a tensor (..., n, ...) of any shape
//           axis - the axis, already checked
//           descending - whether the largest entry comes first
//
// Outputs:
//           S - the sorted values (..., n, ...), the shape of x
//
// See also: sort, argsort, derived_topk

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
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

// The order on detached values; the values themselves keep their gradients.
Tensor derived::sort(const Tensor &x, int axis, bool descending) {
    // 1. the entries in the order of their sorting indices
    return x.take_along_axis(x.detach().argsort(axis, descending), axis);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
