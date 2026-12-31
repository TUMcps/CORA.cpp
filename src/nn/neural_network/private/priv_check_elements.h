// priv_check_elements - the shape of a set of tensors against the input shape of a network
//
// Syntax:
//           priv_check_elements(X, shape);
//
// Inputs:
//           X - the input set
//           shape - the input shape of the network (NeuralNetwork::input_shape)
//
// Outputs:
//           -
//
// See also: NeuralNetwork::evaluate

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/cont_set/cont_set.h"

#include <cstdint>
#include <vector>

namespace cora::nn {

/// Raises Error::dimension_mismatch if X and the network both have tensors, of different shapes.
void priv_check_elements(const sets::ContSet &X, const std::vector<int64_t> &shape);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
