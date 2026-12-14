// priv_module - a network as a torch module
//
// The weights of the layers are registered parameters W0, b0, W1, ...; network() builds the
// NeuralNetwork on them (so a loss's graph reaches the parameters), trained() on detached copies.
// Moving the module (to(device), to(dtype)) moves them; the structure (the activations) is kept.
//
// Syntax:
//           NeuralNetworkModule model(nn);
//           NeuralNetwork net = model->network();
//
// See also: cora/nn/train/module.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/castWeights.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/module.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

NeuralNetworkModuleImpl::NeuralNetworkModuleImpl(const NeuralNetwork &nn) : structure_(nn) {
    // check inputs
    InputChecks checks;

    // 1. refused for anything but dense layers in a chain
    if (!(nn.is_dense() && nn.is_chain())) {
        CORA_FAIL(Error::not_supported, "the network must be dense layers in a chain");
    }
    // 2. the weight and the bias of every layer as parameters
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        params_.push_back(register_parameter("W" + std::to_string(k),
                                             to_torch(nn.pairs().layers[k].W).detach().clone()));
        params_.push_back(register_parameter("b" + std::to_string(k),
                                             to_torch(nn.pairs().layers[k].b).detach().clone()));
    }
}

torch::Tensor NeuralNetworkModuleImpl::forward(const torch::Tensor &x) {
    // 1. the forward pass is the network's own
    return to_torch(network().evaluate(from_torch(x)));
}

NeuralNetwork NeuralNetworkModuleImpl::network() const {
    // 1. the layers of the structure
    std::vector<Layer> layers = structure_.pairs().layers;
    // 2. the parameters' values in them
    for (std::size_t k = 0; k < layers.size(); ++k) {
        layers[k].W = from_torch(params_[2 * k]);
        layers[k].b = from_torch(params_[2 * k + 1]);
    }
    // 3. the network of the layers
    return NeuralNetwork(detail::Pairs{}, layers, structure_.pairs().activations);
}

NeuralNetwork NeuralNetworkModuleImpl::trained(const std::string &device) const {
    // 1. the layers of the structure
    std::vector<Layer> layers = structure_.pairs().layers;
    // 2. a parameter detached and copied, moved to the device if one is given
    const auto move = [&](const torch::Tensor &p) {
        const torch::Tensor d = p.detach().clone();
        return from_torch(device.empty() ? d : d.to(torch_device(device)));
    };
    // 3. the parameters' values in the layers
    for (std::size_t k = 0; k < layers.size(); ++k) {
        layers[k].W = move(params_[2 * k]);
        layers[k].b = move(params_[2 * k + 1]);
    }
    // 4. the network of the layers
    return NeuralNetwork(detail::Pairs{}, layers, structure_.pairs().activations);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
