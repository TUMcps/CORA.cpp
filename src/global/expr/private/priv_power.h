// priv_power - an integer power of a tensor
//
// See also: priv_power.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/evalPoint

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/tensor/tensor.h"

#include <cmath>

namespace cora::tensor {

/// a^n for a tensor and an integer n, by repeated squaring.
Tensor priv_power(const Tensor &a, int n);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
