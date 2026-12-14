// conv2d - a 2-D convolution layer of a neural network (ONNX's Conv)
//
//           y[o, p] = sum_(c, k) K[o, c, k] x[c, p s + k d - pads] + b[o, p]
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. The input is (channels, height, width) in C order, the kernel (out, in /
// groups, kh, kw); Conv2dOptions holds the strides, dilations, pads (top, left, bottom, right) and
// groups. The network multiplies the patches of the input by the kernel (im2col [1],
// linear_map.cpp), never a matrix. Raises Error::wrong_input_in_constructor if the kernel does not
// fit the input or the bias has not one entry per output.
//
// Syntax:
//           L = Conv2d(kernel, bias, input);
//           L = Conv2d(kernel, bias, input, options);
//
// Inputs:
//           kernel - the weights (out, in / groups, kh, kw)
//           bias - one entry per output, the channels times the pixels (m)
//           input - the shape (channels, height, width) of the input in C order
//           options - strides, dilations, pads and groups (Conv2dOptions); optional, default: 1, 1,
//             none, 1
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h
//
// References:
//    [1] K. Chellapilla, S. Puri, P. Simard. "High performance convolutional neural networks for
//        document processing", IWFHR 2006.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnConv2DLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"

#include <array>
#include <cstdint>
#include <vector>

namespace cora::nn {
/// A 2-D convolution's strides, dilations, pads (top, left, bottom, right) and groups.
struct Conv2dOptions {
    /// The stride of the convolution.
    std::array<int64_t, 2> stride{1, 1};
    /// The dilation of the convolution.
    std::array<int64_t, 2> dilation{1, 1};
    /// The padding of the convolution: top, left, bottom, right.
    std::array<int64_t, 4> pads{0, 0, 0, 0};
    /// The number of groups of the convolution.
    int64_t groups = 1;
};

/// A 2-D convolution of the input (channels, height, width) by the kernel (out, in / groups, kh,
/// kw), plus the bias (one entry per output): ONNX's Conv.
struct Conv2d : Layer {
    /// The name of the layer in a network's list (AnyLayer::name).
    static constexpr const char *kName = "conv2d";

    /// The convolution of the input shape by the kernel, with the options' strides and pads.
    Conv2d(const Tensor &kernel, const Tensor &bias, const std::vector<int64_t> &input,
           const Conv2dOptions &options = {});
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
