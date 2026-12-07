// priv_values - the values of a network at rows, with the graph
//
// The network evaluated at the rows (B, n) as torch tensors: the losses and the attacks.
//
// See also: priv_values.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"

#include <torch/torch.h>

namespace cora::nn::rl {

/// The values of a network at the rows x, with the graph.
torch::Tensor priv_values(const NeuralNetwork &net, const torch::Tensor &x);

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
