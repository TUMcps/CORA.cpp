// softplus - the softplus of a sharpness k, an activation layer of a neural network
//
//           y = log(1 + e^(k x)) / k
//
// An activation of a network's list (layer.h): it takes its size from the layer before, at the
// start of a network from its argument; after a linear layer it is the activation of that layer's
// pair, anywhere else it gets the identity map. A sharpness of 1 is the softplus activation itself;
// any other k is three steps, k x, the softplus, then 1 / k (two pairs). Raises
// Error::wrong_input_in_constructor if the sharpness is not finite and above 0.
//
// Syntax:
//           L = Softplus();
//           L = Softplus(sharpness);
//           L = Softplus(sharpness, size);
//
// Inputs:
//           sharpness - the sharpness k, finite and positive; optional, default: 1
//           size - the number of inputs; optional, default: those of the layer before (-1)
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
// CORA: nn/layers/nonlinear/nnSoftPlusLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <cstdint>

namespace cora::nn {
/// The softplus log(1 + e^(k x)) / k of the sharpness k, neuron by neuron: an activation layer.
struct Softplus : AnyLayer {
    /// The softplus of the sharpness on size values (-1: as many as the layer before gives).
    explicit Softplus(double sharpness = 1.0, int64_t size = -1);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
