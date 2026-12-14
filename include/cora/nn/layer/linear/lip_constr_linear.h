// lip_constr_linear - a Lipschitz-constrained linear layer of a neural network
//
//           y = N (W x + b),  N = diag(1 / max(1, |W| 1 / lambda))
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. The rows of W and b are scaled down so that each row of W has an absolute
// sum of at most lambda. Raises Error::wrong_input_in_constructor if lambda is not positive.
//
// Syntax:
//           L = LipConstrLinear(W, b);
//           L = LipConstrLinear(W, b, lambda);
//
// Inputs:
//           W - weights (out, in)
//           b - bias (out)
//           lambda - the Lipschitz bound, positive; optional, default: 1
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h
//
// References: none (CORA's paper is on the training, not the layer)

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnLipConstrLinearLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"

namespace cora::nn {
/// A Lipschitz-constrained linear layer: N (W x + b), N = diag(1 / max(1, |W| 1 / lambda)).
struct LipConstrLinear : Layer {
    /// The name of the layer in a network's list (AnyLayer::name).
    static constexpr const char *kName = "lip_constr_linear";

    /// The layer of the weights W (out, in) and the bias b (out) with the bound lambda.
    LipConstrLinear(const Tensor &W, const Tensor &b, double lambda = 1.0);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
