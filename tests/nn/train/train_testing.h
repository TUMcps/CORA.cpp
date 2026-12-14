// train_testing - what the tests of training share: devices, a seeded network and its data
//
// Syntax:
//           for (const std::string &device : train_test::devices()) { ... }
//
// See also: test_train_gradients_torch.cpp

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <torch/torch.h>
#include <utility>

#include <vector>

namespace train_test {

/// The devices to run on: the CPU, and CUDA where there is one (the others are skipped cleanly).
inline std::vector<std::string> devices() {
    std::vector<std::string> all{"cpu"};
    if (torch::cuda::is_available()) {
        all.emplace_back("cuda");
    }
    return all;
}

/// A network of dense layers (in, hidden..., out) with seeded random weights, in float64.
inline cora::nn::NeuralNetwork network(const std::vector<int64_t> &sizes,
                                       const std::vector<cora::nn::Activation> &activations,
                                       const std::string &device, uint64_t seed) {
    torch::manual_seed(seed);
    const auto options = torch::TensorOptions().dtype(torch::kDouble).device(torch::Device(device));
    std::vector<cora::nn::Layer> layers;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        layers.push_back({cora::from_torch(torch::randn({sizes[k + 1], sizes[k]}, options) /
                                           std::sqrt(double(sizes[k]))),
                          cora::from_torch(0.1 * torch::randn({sizes[k + 1]}, options))});
    }
    return cora::nn::NeuralNetwork(layers, activations);
}

/// The parameters of a network as leaves with gradients (W1, b1, W2, ...), and the network on them.
inline std::vector<torch::Tensor> parameters(const cora::nn::NeuralNetwork &nn) {
    std::vector<torch::Tensor> params;
    for (const auto &layer : nn.layers()) {
        for (const cora::Tensor *p : {&layer.W, &layer.b}) {
            params.push_back(cora::to_torch(*p).detach().clone().set_requires_grad(true));
        }
    }
    return params;
}

inline cora::nn::NeuralNetwork on(const cora::nn::NeuralNetwork &nn,
                                  const std::vector<torch::Tensor> &p) {
    std::vector<cora::nn::Layer> layers = nn.layers();
    for (std::size_t k = 0; k < layers.size(); ++k) {
        layers[k].W = cora::from_torch(p[2 * k]);
        layers[k].b = cora::from_torch(p[2 * k + 1]);
    }
    return cora::nn::NeuralNetwork(layers, nn.activations());
}

/// A two-class problem: N points of [0, 1]^2 labeled by a circle, with one-hot targets (N, 2).
inline std::pair<torch::Tensor, torch::Tensor> circle(int64_t N, const std::string &device,
                                                      uint64_t seed) {
    torch::manual_seed(seed);
    const auto options = torch::TensorOptions().dtype(torch::kDouble).device(torch::Device(device));
    const torch::Tensor x = torch::rand({N, 2}, options);
    const torch::Tensor label = ((x - 0.5).square().sum(1) < 0.1).to(torch::kLong);
    return {x, torch::one_hot(label, 2).to(torch::kDouble)};
}

} // namespace train_test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
