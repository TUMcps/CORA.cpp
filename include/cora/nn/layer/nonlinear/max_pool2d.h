// max_pool2d - the max pooling, a layer of several steps of a neural network
//
//           y[c, p] = max_(k in window(p)) x[c, k],  max(a, b) = b + relu(a - b)
//
// A layer of several steps of a network's list (layer.h): it expands into its pairs (linear map,
// activation), which read the layer before; its size is that of the layer before, at the start of a
// network its argument. The input is (channels, height, width) in C order; a stride of 0 is the
// pool size. It has no neuron by neuron activation: it is lowered, as the ONNX front end does, to
// rounds of pairwise maxima b + relu(a - b) over the items of each window (grouped convolutions
// with the ReLU, then a gather with the second items as a residual), until one item per window is
// left. Raises Error::wrong_input_in_constructor if the pool does not fit into the input.
//
// Syntax:
//           L = MaxPool2d(pool, input);
//           L = MaxPool2d(pool, input, stride);
//
// Inputs:
//           pool - the window (height, width)
//           input - the shape (channels, height, width) of the input in C order
//           stride - the stride of the window; optional, default: the pool size ({0, 0})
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
// CORA: nn/layers/nonlinear/nnMaxPool2DLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <array>
#include <cstdint>
#include <vector>

namespace cora::nn {
/// The max pooling of each window per channel, as rounds of pairwise maxima b + relu(a - b): a
/// layer of several steps.
struct MaxPool2d : AnyLayer {
    /// The max pooling of the input shape (channels, height, width) by the window.
    MaxPool2d(const std::array<int64_t, 2> &pool, const std::vector<int64_t> &input,
              const std::array<int64_t, 2> &stride = {0, 0});
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
