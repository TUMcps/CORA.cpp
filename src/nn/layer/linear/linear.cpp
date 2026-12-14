// linear - a dense linear layer of a neural network
//
//           y = W x + b
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. (W, b) is its short form, in C++ ({W, b}) and in Python. Raises
// Error::wrong_input_in_constructor if W is no matrix or b has not one entry per row of W.
//
// Syntax:
//           L = Linear(W, b);
//
// Inputs:
//           W - weights (out, in)
//           b - bias (out)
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
// CORA: nn/layers/linear/nnLinearLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/linear/linear.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the weights are no matrix or the bias has not one entry per row.
void aux_check_inputs(const Tensor &W, const Tensor &b) {
    const std::vector<int64_t> w =
        W.defined() ? std::vector<int64_t>(W.shape()) : std::vector<int64_t>{};
    if (!(w.size() == 2)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the weights must be a matrix (out, in), got the shape " + shape_text(w));
    }
    if (!(b.defined() && b.shape() == std::vector<int64_t>({w[0]}))) {
        CORA_FAIL(
            Error::wrong_input_in_constructor,
            "the bias must be a vector (" + std::to_string(w[0]) +
                "), one entry per output, got the shape " +
                shape_text(b.defined() ? std::vector<int64_t>(b.shape()) : std::vector<int64_t>{}));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Linear::Linear(const Tensor &weights, const Tensor &bias) : Layer{weights, bias} {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(weights, bias);
    }
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
