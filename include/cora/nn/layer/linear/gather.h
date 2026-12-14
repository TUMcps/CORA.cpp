// gather - a gather layer of a neural network: each output an input or 0, times a factor
//
//           y_i = s_i x_(index_i) + b_i  (an index below 0: y_i = b_i)
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. ONNX's Transpose, Pad, Slice, Reshape and Flatten are gathers; the network
// never makes one a matrix. An input may repeat. Raises Error::wrong_input_in_constructor if an
// index is out of range or the bias or the scale has not one entry per output.
//
// Syntax:
//           L = Gather(index, inputs, bias);
//           L = Gather(index, inputs, bias, scale);
//
// Inputs:
//           index - the input each output reads (outputs); negative: 0
//           inputs - the number of inputs
//           bias - one entry per output (m)
//           scale - the factor of each output (m); optional, default: 1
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
// CORA: nn/layers/other/nnReshapeLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"

#include <cstdint>
#include <vector>

namespace cora::nn {
/// A gather: output i is input index[i] (negative: 0) times scale[i], plus the bias.
struct Gather : Layer {
    /// The name of the layer in a network's list (AnyLayer::name).
    static constexpr const char *kName = "gather";

    /// The gather of the inputs index of `inputs` values, times the factors scale (undefined: 1).
    Gather(const std::vector<int64_t> &index, int64_t inputs, const Tensor &bias,
           const Tensor &scale = Tensor());
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
