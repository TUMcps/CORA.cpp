// module - a network as a torch module
//
// The weights of the layers are registered parameters W0, b0, W1, ...; network() builds the
// NeuralNetwork on them (so a loss's graph reaches the parameters), trained() on detached copies.
// Moving the module (to(device), to(dtype)) moves them; the structure (the activations) is kept.
//
// Syntax:   NeuralNetworkModule model(nn);   NeuralNetwork net = model->network();
// See also: cora/nn/train/module.h
//
// CORA: nn/@neuralNetwork/castWeights.m
// CORA authors: Lukas Koller
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#include "cora/nn/train/module.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

// ===========================================  MAIN  =========================================== //

NeuralNetworkModuleImpl::NeuralNetworkModuleImpl(const NeuralNetwork &nn) : structure_(nn) {
    detail::Entry entry;
    CORA_CHECK(nn.is_dense() && nn.is_chain(), Error::not_supported, [] {
        return std::string("NeuralNetworkModule: the network must be dense layers in a chain");
    });
    for (std::size_t k = 0; k < nn.layers().size(); ++k) {
        params_.push_back(register_parameter("W" + std::to_string(k),
                                             to_torch(nn.layers()[k].W).detach().clone()));
        params_.push_back(register_parameter("b" + std::to_string(k),
                                             to_torch(nn.layers()[k].b).detach().clone()));
    }
}

torch::Tensor NeuralNetworkModuleImpl::forward(const torch::Tensor &x) {
    return to_torch(network().evaluate(from_torch(x)));
}

NeuralNetwork NeuralNetworkModuleImpl::network() const {
    std::vector<NeuralNetwork::Layer> layers = structure_.layers();
    for (std::size_t k = 0; k < layers.size(); ++k) {
        layers[k].W = from_torch(params_[2 * k]);
        layers[k].b = from_torch(params_[2 * k + 1]);
    }
    return NeuralNetwork(layers, structure_.activations());
}

NeuralNetwork NeuralNetworkModuleImpl::trained(const std::string &device) const {
    std::vector<NeuralNetwork::Layer> layers = structure_.layers();
    const auto move = [&](const torch::Tensor &p) {
        const torch::Tensor d = p.detach().clone();
        return from_torch(device.empty() ? d : d.to(torch_device(device)));
    };
    for (std::size_t k = 0; k < layers.size(); ++k) {
        layers[k].W = move(params_[2 * k]);
        layers[k].b = move(params_[2 * k + 1]);
    }
    return NeuralNetwork(layers, structure_.activations());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
