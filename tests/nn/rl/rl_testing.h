// rl_testing - what the tests of reinforcement learning share
//
// Devices, networks of fixed or seeded weights, and a tiny environment (a point on a line).
//
// Syntax:
//           for (const std::string &device : rl_test::devices()) { ... }
//           rl_test::LineEnv env(device, 1);   NeuralNetwork a = rl_test::formula_network(...);
//
// See also: test_rl_agent_torch.cpp

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/agent.h"
#include "testing.h"

#include <torch/torch.h>

#include <cmath>
#include <vector>

namespace rl_test {

/// The devices to run on: the CPU, and CUDA where there is one (the others are skipped cleanly).
inline std::vector<std::string> devices() {
    std::vector<std::string> all{"cpu"};
    if (torch::cuda::is_available()) all.push_back("cuda");
    return all;
}

/// The network of the MATLAB reference: weights 0.8 sin(1.3 i + 0.7 j + k + offset), biases
/// 0.1 cos(i + k + offset) (1-based i, j, k), the activations per layer.
inline cora::NeuralNetwork formula_network(const std::vector<int64_t> &sizes,
                                           const std::vector<cora::Activation> &activations,
                                           double offset, const torch::TensorOptions &options) {
    std::vector<cora::NeuralNetwork::Layer> layers;
    for (std::size_t k = 1; k < sizes.size(); ++k) {
        torch::Tensor W = torch::zeros({sizes[k], sizes[k - 1]}, torch::kDouble),
                      b = torch::zeros({sizes[k]}, torch::kDouble);
        for (int64_t i = 0; i < sizes[k]; ++i) {
            for (int64_t j = 0; j < sizes[k - 1]; ++j)
                W[i][j] =
                    0.8 * std::sin(1.3 * double(i + 1) + 0.7 * double(j + 1) + double(k) + offset);
            b[i] = 0.1 * std::cos(double(i + 1) + double(k) + offset);
        }
        layers.push_back({cora::from_torch(W.to(options)), cora::from_torch(b.to(options))});
    }
    return cora::NeuralNetwork(layers, activations);
}

/// A network with seeded random weights (a torch generator of its own) on the options' device.
inline cora::NeuralNetwork random_network(const std::vector<int64_t> &sizes,
                                          const std::vector<cora::Activation> &activations,
                                          uint64_t seed, const torch::TensorOptions &options) {
    torch::Generator g = torch::make_generator<torch::CPUGeneratorImpl>(seed);
    std::vector<cora::NeuralNetwork::Layer> layers;
    for (std::size_t k = 1; k < sizes.size(); ++k) {
        const torch::Tensor W = torch::randn({sizes[k], sizes[k - 1]}, g, torch::kDouble) /
                                std::sqrt(double(sizes[k - 1]));
        const torch::Tensor b = 0.1 * torch::randn({sizes[k]}, g, torch::kDouble);
        layers.push_back({cora::from_torch(W.to(options)), cora::from_torch(b.to(options))});
    }
    return cora::NeuralNetwork(layers, activations);
}

/// x' = x + 0.2 u on [-1, 1], reward -|x'|, episodes of 10 steps: the optimal action brings x to 0.
class LineEnv : public cora::Environment {
  public:
    LineEnv(const std::string &device, int64_t envs, uint64_t seed = 1)
        : envs_(envs), options_(torch::TensorOptions().dtype(torch::kFloat64).device(device)),
          generator_(torch::make_generator<torch::CPUGeneratorImpl>(seed)) {}
    int64_t num_envs() const override { return envs_; }
    int64_t observation_dim() const override { return 1; }
    int64_t action_dim() const override { return 1; }
    torch::Tensor reset() override {
        // a new episode
        step_ = 0;
        x_ = (2.0 * torch::rand({envs_, 1}, generator_, torch::kFloat64) - 1.0).to(options_);
        return x_.clone();
    }
    cora::StepResult step(const torch::Tensor &action) override {
        x_ = x_ + 0.2 * action.to(options_).clamp(-1.0, 1.0);
        ++step_;
        const torch::Tensor done = torch::full({envs_}, step_ >= 10, options_.dtype(torch::kBool));
        return {x_.clone(), -x_.abs().squeeze(1), done, torch::zeros_like(done)};
    }

  private:
    int64_t envs_, step_ = 0;
    torch::TensorOptions options_;
    torch::Generator generator_;
    torch::Tensor x_;
};

} // namespace rl_test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
