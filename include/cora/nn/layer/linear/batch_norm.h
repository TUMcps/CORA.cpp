// batch_norm - a batch normalization layer of a neural network, in inference mode
//
//           y = (x - mean) / sqrt(var + epsilon) .* scale + offset  (per channel)
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. The input is (channels, height, width); scale, offset, mean and variance are
// one entry or one per channel, folded into one elementwise affine map. Raises
// Error::wrong_input_in_constructor if the input is not (channels, height, width), epsilon is
// negative, or a parameter has neither one entry nor one per channel.
//
// Syntax:
//           L = BatchNorm(scale, offset, mean, var, input);
//           L = BatchNorm(scale, offset, mean, var, input, epsilon);
//
// Inputs:
//           scale - factors, one entry or one per channel (c)
//           offset - offsets, one entry or one per channel (c)
//           mean - the means, one entry or one per channel (c)
//           var - the variances, one entry or one per channel (c)
//           input - the shape (channels, height, width) of the input in C order
//           epsilon - the offset of the variance; optional, default: numerics::kBatchNormEpsilon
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
// CORA: nn/layers/linear/nnBatchNormLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"

#include <cstdint>
#include <vector>

namespace cora::nn {
/// A batch normalization layer in inference mode on the input (channels, height, width):
/// (x - mean) / sqrt(var + epsilon) .* scale + offset per channel, folded into one map.
struct BatchNorm : Layer {
    /// The name of the layer in a network's list (AnyLayer::name).
    static constexpr const char *kName = "batch_norm";

    /// The layer of the channels' parameters on the input shape.
    BatchNorm(const Tensor &scale, const Tensor &offset, const Tensor &mean, const Tensor &var,
              const std::vector<int64_t> &input, double epsilon = numerics::kBatchNormEpsilon);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
