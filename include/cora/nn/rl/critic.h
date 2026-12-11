// critic - the value network of an agent: parameters, target, optimizer and its training step
//
// A Critic maps a state and an action (concatenated, (B, n + m)) to the value (B, 1). Like the
// Actor it holds a torch module, a target that follows it, and torch's optimizer; train() takes one
// step on critic_loss against the temporal-difference targets. A set-based critic propagates the
// noise ball of the state and the action's set (the generators of the batch) as a zonotope.
//
// Syntax:
//           Critic critic(nn, options, tensor_options);
//           q = critic.value(state, action);
//           q = critic.value_target(state, action);
//           RlLoss l = critic.train(batch, target, noise);
//           critic.update_target(tau);
//
// Inputs:
//           nn - a dense chain (n + m -> 1)
//           options - CriticOptions
//           tensor_options - dtype and device
//           state - the states (B, n)
//           action - the actions (B, m)
//           batch - a Batch of transitions
//           target - the temporal-difference targets (B, 1)
//           noise - the perturbation of the observations
//           tau - the share of the network that the target takes
//
// Outputs:
//           q - the values (B, 1)
//           l - the loss of the step
//
// See also: cora/nn/rl/actor.h, cora/nn/rl/losses.h, cora/nn/train/module.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@critic/critic.m
// CORA: nn/rl/@critic/train.m
// CORA: nn/rl/@critic/getPolicyGradient.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/noise.h"
#include "cora/nn/rl/replay_buffer.h"
#include "cora/nn/train/module.h"

#include <memory>

namespace cora::nn::rl {

/// The value network of an agent: its parameters, its target, its optimizer and its training step.
class Critic {
  public:
    /// The critic of a network, with options and the tensor options of the device.
    Critic(const NeuralNetwork &nn, const CriticOptions &options,
           const torch::TensorOptions &tensor_options);
    /// The values (B, 1) of the actions at the states, of the network or of its target; no graph.
    torch::Tensor value(const torch::Tensor &state, const torch::Tensor &action) const;

    /// The value of the target network for a state and an action.
    torch::Tensor value_target(const torch::Tensor &state, const torch::Tensor &action) const;

    /// The network of the critic.
    NeuralNetwork network() const { return module_->network(); }

    /// The target network.
    NeuralNetwork target_network() const { return target_->network(); }
    /// One optimizer step of critic_loss on the batch against the targets (B, 1).
    RlLoss train(const Batch &batch, const torch::Tensor &target, const Noise &noise);

    /// Moves the target network towards the critic by the factor tau.
    void update_target(double tau);

    /// The module of the critic.
    NeuralNetworkModule &module() { return module_; }

    /// The module of the critic, read only.
    const NeuralNetworkModule &module() const { return module_; }
    /// The target network's module (soft updates follow the network).
    NeuralNetworkModule &target() { return target_; }

    /// The module of the target network.
    const NeuralNetworkModule &target() const { return target_; }

    /// The options of the critic.
    const CriticOptions &options() const { return options_; }
    /// A factor on the weight eta of the size of the value set (a ramp over the training; 1: none).
    void set_weight_scale(double scale) { weight_scale_ = scale; }

    /// The optimizer of the critic.
    torch::optim::Optimizer &optimizer() { return *optimizer_; }

  private:
    NeuralNetworkModule module_, target_;
    CriticOptions options_;
    double weight_scale_ = 1.0;
    std::unique_ptr<torch::optim::Optimizer> optimizer_;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
