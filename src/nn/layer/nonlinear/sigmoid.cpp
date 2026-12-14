// sigmoid - the logistic sigmoid, an activation layer of a neural network
//
//           y = 1 / (1 + e^(-x))
//
// An activation of a network's list (layer.h): the logistic sigmoid of every neuron. It takes its
// size from the layer before; at the start of a network the size is its argument. After a linear
// layer it is the activation of that layer's pair, anywhere else it gets the identity map. A set is
// enclosed neuron by neuron by a line and an error (NnOptions::poly_method).
//
// Syntax:
//           L = Sigmoid();
//           L = Sigmoid(size);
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
// CORA: nn/layers/nonlinear/nnSigmoidLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/nonlinear/sigmoid.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/activation.h"

#include <cstdint>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

Sigmoid::Sigmoid(int64_t size) : AnyLayer(Activation::sigmoid, "sigmoid", size) {}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
