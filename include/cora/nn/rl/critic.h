// critic - the value network of an agent: parameters, target, optimizer and its training step
//
// A Critic maps a state and an action (concatenated, (B, n + m)) to the value (B, 1). Like the
// Actor it holds a torch module, a target that follows it, and torch's optimizer; train() takes one
// step on critic_loss against the temporal-difference targets. A set-based critic propagates the
// noise ball of the state and the action's set (the generators of the batch) as a zonotope.
//
// Syntax:
//           Critic critic(nn, options, tensor_options);   q = critic.value(state, action);
//           RlLoss l = critic.train(batch, target, noise);   critic.update_target(tau);
//
// Inputs:
//           nn - a dense chain, options - CriticOptions, tensor_options - dtype and device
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

#include "cora/nn/rl/losses.h"
#include "cora/nn/train/optimizer.h"

#include <memory>

namespace cora {

class Critic {
  public:
    Critic(const NeuralNetwork &nn, const CriticOptions &options,
           const torch::TensorOptions &tensor_options);
    /// The values (B, 1) of the actions at the states, of the network or of its target; no graph.
    torch::Tensor value(const torch::Tensor &state, const torch::Tensor &action) const;
    torch::Tensor value_target(const torch::Tensor &state, const torch::Tensor &action) const;
    NeuralNetwork network() const { return module_->network(); }
    NeuralNetwork target_network() const { return target_->network(); }
    /// One optimizer step of critic_loss on the batch against the targets (B, 1).
    RlLoss train(const Batch &batch, const torch::Tensor &target, const Noise &noise);
    void update_target(double tau);
    NeuralNetworkModule &module() { return module_; }
    const NeuralNetworkModule &module() const { return module_; }
    /// The target network's module (soft updates follow the network).
    NeuralNetworkModule &target() { return target_; }
    const NeuralNetworkModule &target() const { return target_; }
    const CriticOptions &options() const { return options_; }
    /// A factor on the weight eta of the size of the value set (a ramp over the training; 1: none).
    void set_weight_scale(double scale) { weight_scale_ = scale; }
    torch::optim::Optimizer &optimizer() { return *optimizer_; }

  private:
    NeuralNetworkModule module_, target_;
    CriticOptions options_;
    double weight_scale_ = 1.0;
    std::unique_ptr<torch::optim::Optimizer> optimizer_;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
