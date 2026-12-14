// rl_testing - what the tests of reinforcement learning share
//
// Devices, networks of fixed or seeded weights, a tiny environment (a point on a line), and the
// small agents, transitions and control environment of the tests of one operation each.
//
// Syntax:
//           for (const std::string &device : rl_test::devices()) { ... }
//           rl_test::LineEnv env(device, 1);   NeuralNetwork a = rl_test::formula_network(...);
//           cora::nn::rl::DdpgAgent agent(rl_test::small_actor(2, 1), rl_test::small_critic(3), o);
//
// See also: test_rl_agent_torch.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/backend/torch.h"
#include "cora/global/expr.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "cora/nn/rl/options/exploration.h"
#include "cora/nn/rl/replay_buffer.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace rl_test {

/// The devices to run on: the CPU, and CUDA where there is one (the others are skipped cleanly).
inline std::vector<std::string> devices() {
    std::vector<std::string> all{"cpu"};
    if (torch::cuda::is_available()) {
        all.emplace_back("cuda");
    }
    return all;
}

/// The network of the MATLAB reference: weights 0.8 sin(1.3 i + 0.7 j + k + offset), biases
/// 0.1 cos(i + k + offset) (1-based i, j, k), each linear layer followed by its activation (the
/// last by none if the list is one short).
inline cora::nn::NeuralNetwork formula_network(const std::vector<int64_t> &sizes,
                                               const std::vector<cora::nn::AnyLayer> &activations,
                                               double offset, const torch::TensorOptions &options) {
    std::vector<cora::nn::AnyLayer> layers;
    for (std::size_t k = 1; k < sizes.size(); ++k) {
        torch::Tensor W = torch::zeros({sizes[k], sizes[k - 1]}, torch::kDouble),
                      b = torch::zeros({sizes[k]}, torch::kDouble);
        for (int64_t i = 0; i < sizes[k]; ++i) {
            for (int64_t j = 0; j < sizes[k - 1]; ++j) {
                W[i][j] =
                    0.8 * std::sin(1.3 * double(i + 1) + 0.7 * double(j + 1) + double(k) + offset);
            }
            b[i] = 0.1 * std::cos(double(i + 1) + double(k) + offset);
        }
        layers.emplace_back(
            cora::nn::Linear(cora::from_torch(W.to(options)), cora::from_torch(b.to(options))));
        if (k - 1 < activations.size()) {
            layers.push_back(activations[k - 1]);
        }
    }
    return cora::nn::NeuralNetwork(layers);
}

/// A network with seeded random weights (a torch generator of its own) on the options' device,
/// each linear layer followed by its activation (the last by none if the list is one short).
inline cora::nn::NeuralNetwork random_network(const std::vector<int64_t> &sizes,
                                              const std::vector<cora::nn::AnyLayer> &activations,
                                              uint64_t seed, const torch::TensorOptions &options) {
    torch::Generator g = torch::make_generator<torch::CPUGeneratorImpl>(seed);
    std::vector<cora::nn::AnyLayer> layers;
    for (std::size_t k = 1; k < sizes.size(); ++k) {
        const torch::Tensor W = torch::randn({sizes[k], sizes[k - 1]}, g, torch::kDouble) /
                                std::sqrt(double(sizes[k - 1]));
        const torch::Tensor b = 0.1 * torch::randn({sizes[k]}, g, torch::kDouble);
        layers.emplace_back(
            cora::nn::Linear(cora::from_torch(W.to(options)), cora::from_torch(b.to(options))));
        if (k - 1 < activations.size()) {
            layers.push_back(activations[k - 1]);
        }
    }
    return cora::nn::NeuralNetwork(layers);
}

/// x' = x + 0.2 u on [-1, 1], reward -|x'|, episodes of 10 steps: the optimal action brings x to 0.
class LineEnv : public cora::nn::rl::Environment {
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
    cora::nn::rl::StepResult step(const torch::Tensor &action) override {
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

/// The dtype and device of the tests of one operation: float64 on the CPU.
inline torch::TensorOptions cpu64() { return torch::TensorOptions().dtype(torch::kFloat64); }

/// A seeded actor (n -> 8 -> m, relu and tanh) in float64 on the CPU.
inline cora::nn::NeuralNetwork small_actor(int64_t n, int64_t m, uint64_t seed = 2) {
    return random_network({n, 8, m}, {cora::nn::ReLU(), cora::nn::Tanh()}, seed, cpu64());
}

/// A seeded critic (inputs -> 8 -> 1, relu and identity) in float64 on the CPU.
inline cora::nn::NeuralNetwork small_critic(int64_t inputs, uint64_t seed = 3) {
    return random_network({inputs, 8, 1}, {cora::nn::ReLU()}, seed, cpu64());
}

/// The options of a small DDPG agent on the CPU: a batch of 4 from a buffer of 64.
inline cora::nn::rl::DdpgOptions small_options() {
    cora::nn::rl::DdpgOptions o;
    o.batch_size = 4, o.buffer_size = 64, o.gamma = 0.9, o.tau = 0.05, o.device = "cpu";
    o.noise.radius = 0.05;
    o.exploration.type = cora::nn::rl::Exploration::Type::gaussian;
    o.exploration.scale = 0.3;
    return o;
}

/// The same options with a set-based actor and critic.
inline cora::nn::rl::DdpgOptions set_options() {
    cora::nn::rl::DdpgOptions o = small_options();
    o.actor.method = cora::nn::rl::SetActor{};
    o.critic.method = cora::nn::rl::SetCritic{};
    return o;
}

/// N transitions of states (N, n) and actions (N, m) drawn from torch's seeded generator.
inline cora::nn::rl::ReplayTransition transitions(int64_t N, int64_t n, int64_t m) {
    torch::manual_seed(4);
    const auto o = cpu64();
    return {torch::rand({N, n}, o), torch::rand({N, m}, o) * 2.0 - 1.0, torch::rand({N}, o),
            torch::rand({N, n}, o), torch::zeros({N}, o)};
}

/// CORA's Quadrocopter 1D (x1' = x2, x2' = (u + 1) / (2 m) - g) for three steps of 0.1, with
/// CORA's rewards and collision, and the worst case of the reward over a reachable set.
inline cora::nn::rl::CtrlEnvironment quad_env(bool with_sets = true) {
    using cora::tensor::Expr;
    const double mass = 0.05, g = 9.81;
    cora::nn::rl::EnvOptions o;
    o.x0_inf = {-4.0, 0.0};
    o.x0_sup = {4.0, 0.0};
    o.dt = 0.1, o.time_step = 0.05, o.max_step = 0.05, o.max_steps = 3, o.device = "cpu";
    o.reach.time_step = 0.05;
    // the plant, the reward at the end of a step and the collision at any time
    cora::nn::rl::CtrlEnvironment env(
        cora::dynamics::NonlinearSys(
            [=](const std::vector<cora::tensor::Expr> &x,
                const std::vector<cora::tensor::Expr> &u) {
                return std::vector<cora::tensor::Expr>{x[1], (u[0] + 1.0) / (2 * mass) - g};
            },
            2, 1),
        [](const torch::Tensor &x, const torch::Tensor &) {
            return -(x.select(1, x.size(1) - 1).abs() * torch::tensor({1.0, 0.01}, x.options()))
                        .sum(1);
        },
        [](const torch::Tensor &x) { return (x.slice(2, 0, 2).abs() < 0.05).all(2).all(1); }, o);
    if (!with_sets) {
        return env;
    }
    // the reward and the collision of the set-valued steps
    env.set_set_functions(
        [](const cora::dynamics::ReachSet<> &R) {
            // the worst case of w x over the last set, w = (1, 0.01, 0)
            const cora::sets::Zonotope &Z = R.time_point.back();
            const torch::TensorOptions on = cora::to_torch(Z.center()).options();
            const double upper =
                Z.support_function(cora::from_torch(torch::tensor({1.0, 0.01, 0.0}, on))).item();
            const double lower =
                -Z.support_function(cora::from_torch(torch::tensor({-1.0, -0.01, 0.0}, on))).item();
            return -std::max(std::abs(lower), std::abs(upper));
        },
        [](const cora::dynamics::ReachSet<> &R) {
            return cora::to_torch(R.time_point.front().center()).norm().item<double>() < 0.05;
        });
    return env;
}

} // namespace rl_test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
