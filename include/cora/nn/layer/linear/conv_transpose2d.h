// conv_transpose2d - a transposed 2-D convolution layer of a neural network (ONNX's ConvTranspose)
//
//           y = K^T x + b  (K: the convolution from y's shape back to x's)
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. It is the transpose of the convolution from its output (channels, height,
// width) back to its input, with the same options; the kernel is (in, out / groups, kh, kw). Raises
// Error::wrong_input_in_constructor if the kernel does not fit the output or the bias has not one
// entry per output.
//
// Syntax:
//           L = ConvTranspose2d(kernel, bias, output);
//           L = ConvTranspose2d(kernel, bias, output, options);
//
// Inputs:
//           kernel - the weights (in, out / groups, kh, kw)
//           bias - one entry per output, the channels times the pixels (m)
//           output - the shape (channels, height, width) of the output in C order
//           options - strides, dilations, pads and groups (Conv2dOptions); optional, default: 1, 1,
//             none, 1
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
// CORA: nn/layers/linear/nnConvTranspose2DLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"

#include <cstdint>
#include <vector>

namespace cora::nn {
/// The transposed convolution: the transpose of the convolution from the output (channels,
/// height, width) back to the input, by the kernel (in, out / groups, kh, kw): ONNX's
/// ConvTranspose.
struct ConvTranspose2d : Layer {
    /// The name of the layer in a network's list (AnyLayer::name).
    static constexpr const char *kName = "conv_transpose2d";

    /// The transposed convolution onto the output shape, with the options' strides and pads.
    ConvTranspose2d(const Tensor &kernel, const Tensor &bias, const std::vector<int64_t> &output,
                    const Conv2dOptions &options = {});
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
