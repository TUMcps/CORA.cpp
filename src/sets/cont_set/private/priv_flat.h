// priv_flat - tensors with the axes of the elements as vectors of the entries
//
// Syntax:
//           x = priv_flat(y, shape);
//
// Inputs:
//           y - centers, bounds or generators (..., elem...)
//           shape - the shape (elem...) of an element
//
// Outputs:
//           x - the same numbers (..., n), n the entries of an element; no copy on the CPU
//
// See also: ContSet::flattened, tensor_shape.cpp

// Authors:       Claude Opus 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

namespace cora::sets {

/// y (..., elem...) as (..., n); raises Error::wrong_input_in_constructor if y does not end in the
/// axes of the shape.
Tensor priv_flat(const Tensor &y, const Shape &shape);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
