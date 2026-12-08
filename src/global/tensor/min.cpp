// min - the smallest entry of a tensor, along an axis or over all entries
//
// Without an axis the smallest of all entries, whatever the shape (along the one axis of the
// flattened tensor), as a (1, 1) tensor; with an axis the smallest of each line along it. The
// backends agree exactly.
//
// Syntax:
//           m = T.min(axis);
//           m = T.min(axis, keepdims);
//           m = T.min();
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape with at least one entry along the axis
//           axis - the axis, negative counts from the end; outside the axes raises
//             Error::wrong_value
//           keepdims - whether the axis stays with size 1; optional, default false
//
// Outputs:
//           m - the smallest entries (...), the shape of T without the axis (size 1 there if
//             keepdims); (1, 1) without an axis
//
// See also: max, sum, reduce

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::min() const { return reshape({numel()}).min(0).reshape({1, 1}); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
