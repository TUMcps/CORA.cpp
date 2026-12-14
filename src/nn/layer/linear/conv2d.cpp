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

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/linear/conv2d.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"

#include <cstdint>
#include <vector>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

Conv2d::Conv2d(const Tensor &kernel, const Tensor &bias, const std::vector<int64_t> &input,
               const Conv2dOptions &options)
    : Layer(aux_conv2d_layer(kernel, bias, input, options)) {}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
