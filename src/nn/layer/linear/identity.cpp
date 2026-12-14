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

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/linear/identity.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/gather.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The gather of every input to its own output, without a bias.
CORA_FROM_NUMBERS Layer aux_identity(int64_t n) {
    std::vector<int64_t> index(static_cast<std::size_t>(n));
    std::iota(index.begin(), index.end(), int64_t(0));
    return Gather(index, n, Tensor::zeros({n}));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Identity are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the identity needs at least one value, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Identity::Identity(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the gather of every input to its own output
    static_cast<Layer &>(*this) = aux_identity(n);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
