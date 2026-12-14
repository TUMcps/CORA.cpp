// elementwise_affine - an elementwise affine layer of a neural network
//
//           y = scale .* x + offset
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. The scale and the offset are one entry (all values) or one per value; the
// layer is a gather with factors. Raises Error::wrong_input_in_constructor if the scale or the
// offset has neither one entry nor n.
//
// Syntax:
//           L = ElementwiseAffine(scale, offset, n);
//
// Inputs:
//           scale - factors, one entry or one per value (n)
//           offset - offsets, one entry or one per value (n)
//           n - the number of values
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
// CORA: nn/layers/linear/nnElementwiseAffineLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"

#include <cstdint>

namespace cora::nn {
/// An elementwise affine layer, scale .* x + offset on n values (one entry each, or n).
struct ElementwiseAffine : Layer {
    /// The name of the layer in a network's list (AnyLayer::name).
    static constexpr const char *kName = "elementwise_affine";

    /// The layer of the factors and offsets on n values.
    ElementwiseAffine(const Tensor &scale, const Tensor &offset, int64_t n);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
