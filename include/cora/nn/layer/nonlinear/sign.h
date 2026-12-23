// sign - the sign, an activation layer of a neural network
//
//           y = sign x
//
// An activation of a network's list (layer.h): the sign of every neuron. It takes its size from the
// layer before; at the start of a network the size is its argument. After a linear layer it is the
// activation of that layer's pair, anywhere else it gets the identity map. A layer of VNN-COMP's
// networks; a set is enclosed neuron by neuron.
//
// Syntax:
//           L = Sign();
//           L = Sign(size);
//
// Inputs:
//           size - the number of inputs; optional, default: those of the layer before (-1)
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the sign of VNN-COMP's networks has no CORA layer
// CORA.cpp: coracpp/neuralNetwork/sign_layer

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <cstdint>

namespace cora::nn {
/// The sign, sign x, neuron by neuron: an activation layer.
struct Sign : AnyLayer {
    /// The activation on size values (-1: as many as the layer before gives).
    explicit Sign(int64_t size = -1);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
