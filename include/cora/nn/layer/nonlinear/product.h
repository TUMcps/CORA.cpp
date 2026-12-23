// product - the product of the two halves of the inputs, an activation layer of a neural network
//
//           y = [a .* b; 0]  for  x = [a; b]
//
// An activation of a network's list (layer.h): the product of the two halves of the inputs of every
// neuron. It takes its size from the layer before; at the start of a network the size is its
// argument. After a linear layer it is the activation of that layer's pair, anywhere else it gets
// the identity map. A layer of VNN-COMP's networks (an even number of inputs); verify only, no set
// evaluation.
//
// Syntax:
//           L = Product();
//           L = Product(size);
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

// CORA.cpp only: the product of VNN-COMP's networks has no CORA layer
// CORA.cpp: coracpp/neuralNetwork/product_layer

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <cstdint>

namespace cora::nn {
/// The product of the two halves of the inputs, [a .* b; 0]  for  x = [a; b], neuron by neuron: an
/// activation layer.
struct Product : AnyLayer {
    /// The activation on size values (-1: as many as the layer before gives).
    explicit Product(int64_t size = -1);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
