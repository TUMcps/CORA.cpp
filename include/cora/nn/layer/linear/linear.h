// linear - a dense linear layer of a neural network
//
//           y = W x + b
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. (W, b) is its short form, in C++ ({W, b}) and in Python.
//
// Syntax:
//           L = Linear(W, b);
//
// Inputs:
//           W - weights (out, in)
//           b - bias (out)
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnLinearLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"

namespace cora::nn {
/// A dense linear layer, W x + b: the weights W (out, in) and the bias b (out).
struct Linear : Layer {
    /// The name of the layer in a network's list (AnyLayer::name).
    static constexpr const char *kName = "linear";

    /// The layer of the weights W (out, in) and the bias b (out).
    Linear(const Tensor &W, const Tensor &b);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
