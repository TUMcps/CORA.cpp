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

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/linear/lip_constr_linear.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LipConstrLinear are wrong.
void aux_check_inputs(double lambda) {
    if (!(lambda > 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor, std::string("lambda must be positive"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LipConstrLinear::LipConstrLinear(const Tensor &weights, const Tensor &bias, double lambda) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(lambda);
    }

    // 1. N = diag(1 / max(1, |W| 1 / lambda)) scales the rows of W and b
    const Tensor norm = (weights.abs().sum(1) / lambda).maximum(1.0);
    // 2. the normalized weights
    W = weights.divide(norm.reshape({norm.numel(), 1}));
    // 3. the normalized bias
    b = bias.divide(norm);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
