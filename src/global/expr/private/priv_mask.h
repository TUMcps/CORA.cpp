// priv_mask - a mask tensor of 0 and 1 from decisions on the host
//
// See also: priv_mask.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <vector>

namespace cora::tensor {

/// The mask of `like`'s shape with 1 where the flag is set: a decision made on the host values,
/// applied as a product so that the values stay on the tensor.
Tensor priv_mask(const Tensor &like, const std::vector<double> &flags);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
