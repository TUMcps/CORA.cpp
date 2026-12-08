// sum - the sum of the entries of a tensor, along an axis or over all entries
//
// Without an axis the sum of all entries, whatever the shape (along the one axis of the flattened
// tensor), as a (1, 1) tensor; the sum of a tensor without entries is 0. With an axis the sum of
// each line along it. The rounding is that of the backend (lean: nested to the right as in the
// CORALean oracle; ops.def).
//
// Syntax:
//           s = T.sum(axis);
//           s = T.sum(axis, keepdims);
//           s = T.sum();
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           axis - the axis, negative counts from the end; outside the axes raises
//             Error::wrong_value
//           keepdims - whether the axis stays with size 1; optional, default false
//
// Outputs:
//           s - the sums (...), the shape of T without the axis (size 1 there if keepdims); (1, 1)
//             without an axis
//
// See also: max, min, reduce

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

Tensor Tensor::sum() const { return reshape({numel()}).sum(0).reshape({1, 1}); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
