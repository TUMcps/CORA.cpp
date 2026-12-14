// tanh - the hyperbolic tangent, an activation layer of a neural network
//
//           y = tanh x
//
// An activation of a network's list (layer.h): the hyperbolic tangent of every neuron. It takes its
// size from the layer before; at the start of a network the size is its argument. After a linear
// layer it is the activation of that layer's pair, anywhere else it gets the identity map. A set is
// enclosed neuron by neuron by a line and an error (NnOptions::poly_method).
//
// Syntax:
//           L = Tanh();
//           L = Tanh(size);
//
// Inputs:
//           size - the number of inputs; optional, default: those of the layer before (-1)
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h
//
// References: none (the enclosure of the activation stands in evaluate.cpp)

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnTanhLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <cstdint>

namespace cora::nn {
/// The hyperbolic tangent, tanh x, neuron by neuron: an activation layer.
struct Tanh : AnyLayer {
    /// The activation on size values (-1: as many as the layer before gives).
    explicit Tanh(int64_t size = -1);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
