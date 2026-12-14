// identity - the identity layer of a neural network
//
//           y = x
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. It is the gather of every input to its own output, never a matrix; the
// network puts it in front of an activation that has no linear layer before it. Raises
// Error::wrong_input_in_constructor if n is below 1.
//
// Syntax:
//           L = Identity(n);
//
// Inputs:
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
// CORA: nn/layers/linear/nnIdentityLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <cstdint>

namespace cora::nn {
/// The identity on n values, as the gather of every input to its own output.
struct Identity : Layer {
    /// The name of the layer in a network's list (AnyLayer::name).
    static constexpr const char *kName = "identity";

    /// The identity on n values.
    explicit Identity(int64_t n);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
