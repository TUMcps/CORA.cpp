// actor - the policy network of an agent: parameters, target, optimizer and its training step
//
// An Actor holds the network as the parameters of a torch module (NeuralNetworkModule), a target
// copy that follows it by soft updates, and torch's optimizer from the options. act() evaluates
// the observations (B, n) on the device; train() takes one optimizer step on actor_loss against a
// critic: only the actor's parameters get gradients.
//
// Syntax:
//           Actor actor(nn, options, tensor_options);
//           a = actor.act(obs);
//           a = actor.act_target(obs);
//           RlLoss l = actor.train(critic, state, noise);
//           actor.update_target(tau);
//
// Inputs:
//           nn - a dense chain (n -> m)
//           options - ActorOptions
//           tensor_options - dtype and device
//           obs - the observations (B, n)
//           critic - the critic that values the actions
//           state - the observations of the batch (B, n)
//           noise - the perturbation of the observations
//           tau - the share of the network that the target takes
//
// Outputs:
//           a - the actions (B, m)
//           l - the loss of the step
//
// See also: cora/nn/rl/critic.h, cora/nn/rl/losses.h, cora/nn/train/module.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@actor/actor.m
// CORA: nn/rl/@actor/train.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/noise.h"
#include "cora/nn/train/module.h"

#include <cstdint>
#include <memory>

namespace cora::nn::rl {

/// The policy network of an agent: its parameters, its target, its optimizer and its training step.
class Actor {
  public:
    /// The actor of a network, with options and the tensor options of the device.
    Actor(const NeuralNetwork &nn, const ActorOptions &options,
          const torch::TensorOptions &tensor_options);
    /// The actions (B, m) of the network, or of its target, at the observations (B, n); no graph.
    torch::Tensor act(const torch::Tensor &observation) const;

    /// The action of the target network for an observation.
    torch::Tensor act_target(const torch::Tensor &observation) const;
    /// The network on the parameters now (differentiable in them), and on the target's.
    NeuralNetwork network() const { return module_->network(); }

    /// The target network.
    NeuralNetwork target_network() const { return target_->network(); }
    /// Whether the last layer has an activation (the actions are then clamped to [-1, 1]).
    bool bounded() const;
    /// The generators of the action sets of a batch over the noise (q, with the errors).
    int64_t action_generators(const Noise &noise) const;
    /// One optimizer step of the loss against `critic` on the observations.
    RlLoss train(const Critic &critic, const torch::Tensor &state, const Noise &noise);
    /// The target follows the network: tau network + (1 - tau) target.
    void update_target(double tau);

    /// The module of the actor.
    NeuralNetworkModule &module() { return module_; }

    /// The module of the actor, read only.
    const NeuralNetworkModule &module() const { return module_; }
    /// The target network's module (soft updates follow the network).
    NeuralNetworkModule &target() { return target_; }

    /// The module of the target network.
    const NeuralNetworkModule &target() const { return target_; }

    /// The options of the actor.
    const ActorOptions &options() const { return options_; }
    /// A factor on the weights eta of the sizes of the sets (a ramp over the training; 1: none).
    void set_weight_scale(double scale) { weight_scale_ = scale; }

    /// The optimizer of the actor.
    torch::optim::Optimizer &optimizer() { return *optimizer_; }

  private:
    NeuralNetworkModule module_, target_;
    ActorOptions options_;
    double weight_scale_ = 1.0;
    std::unique_ptr<torch::optim::Optimizer> optimizer_;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
