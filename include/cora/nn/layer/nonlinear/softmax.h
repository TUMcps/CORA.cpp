// softmax - the softmax, a layer of several steps of a neural network
//
//           y_i = e^(x_i - max x) / sum_j e^(x_j - max x) = 1 / sum_j e^(x_j - x_i)
//
// A layer of several steps of a network's list (layer.h): it expands into its pairs (linear map,
// activation), which read the layer before; its size is that of the layer before, at the start of a
// network its argument. It has no neuron by neuron activation: it is lowered, as the ONNX front end
// does, to the differences x_j - x_i with the exp activation (a gather and its residual), then
// their sums over j with the reciprocal 1 / max(s, 1) (a 1 x 1 convolution), which a set
// propagation encloses neuron by neuron. The two pairs are the same function as the softmax.
//
// Syntax:
//           L = Softmax();
//           L = Softmax(size);
//
// Inputs:
//           size - the number of inputs; optional, default: those of the layer before (-1)
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h
//
// References: none (the paper CORA cites is on the set evaluation, evaluate.cpp)

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnSoftmaxLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <cstdint>

namespace cora::nn {
/// The softmax e^(x_i) / sum_j e^(x_j), as its two pairs: a layer of several steps.
struct Softmax : AnyLayer {
    /// The softmax on size values (-1: as many as the layer before gives).
    explicit Softmax(int64_t size = -1);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
