// avg_pool2d - an average pooling layer of a neural network
//
//           y[c, p] = (1 / (kh kw)) sum_(k in window(p)) x[c, k]
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. The mean of each pool window per channel, as a depthwise convolution of a
// kernel of ones; a stride of 0 is the pool size. Raises Error::wrong_input_in_constructor if the
// pool size is below 1 or the input is not (channels, height, width).
//
// Syntax:
//           L = AvgPool2d(pool, input);
//           L = AvgPool2d(pool, input, stride);
//           L = AvgPool2d(pool, input, stride, pads);
//
// Inputs:
//           pool - the window (height, width)
//           input - the shape (channels, height, width) of the input in C order
//           stride - the stride of the window; optional, default: the pool size ({0, 0})
//           pads - the padding (top, left, bottom, right) of the input; optional, default: none
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h
//
// References: none (CORA's paper is on the set evaluation, not the pooling)

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnAvgPool2DLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <array>
#include <cstdint>
#include <vector>

namespace cora::nn {
/// An average pooling layer: the mean of each pool window per channel (a depthwise
/// convolution); a stride of 0 is the pool size.
struct AvgPool2d : Layer {
    /// The name of the layer in a network's list (AnyLayer::name).
    static constexpr const char *kName = "avg_pool2d";

    /// The pooling of the input shape (channels, height, width) by the window.
    AvgPool2d(const std::array<int64_t, 2> &pool, const std::vector<int64_t> &input,
              const std::array<int64_t, 2> &stride = {0, 0},
              const std::array<int64_t, 4> &pads = {0, 0, 0, 0});
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
