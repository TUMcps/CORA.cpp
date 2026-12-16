// priv_constant - a constant tensor of the shape and backend of another
//
// See also: priv_constant.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/tensor/tensor.h"

#include <cmath>

namespace cora::tensor {

/// A tensor of the shape and backend of `like` filled with `value`; without `like` (a constant
/// with no state to follow), a 1x1 one on the current backend.
CORA_FROM_NUMBERS Tensor priv_constant(const Tensor &like, double value);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
