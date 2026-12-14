// cast_network - an agent's network on the agent's dtype and device
//
// The dense chain with its weights as torch tensors of the dtype and device of the options,
// whatever backend they were on; another network is refused.
//
// Syntax:
//           NeuralNetwork net = cast_network(nn, options);
//
// Inputs:
//           nn - a dense chain
//           options - dtype and device
//
// Outputs:
//           net - the network on libtorch
//
// See also: cora/nn/rl/losses.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's networks are MATLAB arrays, there is nothing to cast

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/losses.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cstdint>
#include <vector>

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

NeuralNetwork cast_network(const NeuralNetwork &nn, const torch::TensorOptions &options) {
    // 1. fail if the network is not a dense chain
    if (!(nn.is_dense() && nn.is_chain())) {
        CORA_FAIL(Error::not_supported, "the network of an agent must be dense layers in a chain");
    }
    // 2. the weights as torch tensors of the agent's dtype and device, whatever backend they are on
    const auto torch_weights = [&](const Tensor &t) {
        // NOLINTNEXTLINE(backend): a network built on another backend is moved to libtorch here
        if (is_torch(t)) {
            return to_torch(t).detach().to(options);
        }
        const std::vector<double> values = t.data();
        std::vector<int64_t> shape(t.shape().begin(), t.shape().end());
        return torch::from_blob(const_cast<double *>(values.data()), shape, torch::kFloat64)
            .clone()
            .to(options);
    };
    // 3. the layers of the network
    std::vector<Layer> layers;
    // 4. the layers cast
    for (const Layer &layer : nn.pairs().layers) {
        layers.push_back({from_torch(torch_weights(layer.W)), from_torch(torch_weights(layer.b))});
    }
    // 5. the cast network
    return NeuralNetwork(nn::detail::Pairs{}, layers, nn.pairs().activations);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
