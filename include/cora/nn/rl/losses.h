// losses - the pieces of an actor-critic update, usable in your own loop
//
// The temporal-difference target, the soft update of a target network, the logarithmic volume of a
// set of generators, the loss of a critic and of an actor with their autograd graphs, and the
// adversarial attacks on an observation. Each is a function of networks (NeuralNetwork on
// parameters with gradients, as NeuralNetworkModule::network() gives) and tensors, so that a
// program can write `critic_loss(...).total.backward()` and step its own optimizer; the agents of
// agent.h compose them. Set-based actor and critic follow Wendl et al.: the generators of the
// perturbed observation are the noise's, of the action those of the actor's output set, and the
// loss adds eta times the logarithm of the size of the output set to the loss of its center.
//
// Syntax:
//           RlLoss l = critic_loss(critic_net, batch, target, noise, SetCritic{});
//           RlLoss a = actor_loss(actor_net, critic_net, state, noise, SetActor{}, SetCritic{});
//
// Inputs:
//           critic_net - the critic's network on torch tensors with gradients
//           actor_net - the actor's network on torch tensors with gradients
//           batch - a Batch of transitions
//           target - the TD targets (B, 1)
//           state - the observations (B, n)
//           noise - the perturbation of the observations
//
// Outputs:
//           l - l.total, the loss to minimize; l.center, the part of the center; l.vol, the size
//           a - the same for the actor
//
// See also: cora/nn/rl/agent.h, cora/nn/rl/options.h, cora/nn/train/loss.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.
//    [2] A. Pattanaik, Z. Tang, S. Liu, G. Bommannan, G. Chowdhary. "Robust deep reinforcement
//        learning with adversarial attacks", AAMAS 2018.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@critic/train.m
// CORA: nn/rl/@critic/getPolicyGradient.m
// CORA: nn/rl/@actor/train.m
// CORA: nn/rl/agents/@agentRL/computeAdversarialAttack.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/noise.h"
#include "cora/nn/rl/options/set_propagation.h"
#include "cora/nn/rl/replay_buffer.h"
#include "cora/nn/train/module.h"

#include <cstdint>

namespace cora::nn::rl {

/// The scalars of a loss with their graph: the total, the loss of the center, the size term.
struct RlLoss {
    /// The total loss.
    torch::Tensor total;
    /// The loss of the center.
    torch::Tensor center;
    /// The loss of the volume.
    torch::Tensor vol;
};

/// The output set of a network over a batch of zonotopes (B, n), (B, q, n): center (B, m) and
/// generators (B, q + errors, m).
struct SetValue {
    /// The center of the set of the value.
    torch::Tensor c;
    /// The generators of the set of the value.
    torch::Tensor G;
};

/// The value of a network on a set of the center c and the generators G.
SetValue evaluate_set(const NeuralNetwork &net, const torch::Tensor &c, const torch::Tensor &G,
                      const SetPropagation &propagation);

/// The dense chain of an agent's network moved to the dtype and device of the tensor options.
NeuralNetwork cast_network(const NeuralNetwork &nn, const torch::TensorOptions &options);

/// The generators (B, q, n) of the noise ball around n-dimensional observations, as options.
torch::Tensor noise_generators(const Noise &noise, int64_t n, int64_t batch,
                               const torch::TensorOptions &options);

/// The generators G (B, q, k) zero-padded to q_total rows.
torch::Tensor pad_generators(const torch::Tensor &G, int64_t q_total);

/// The volume loss of the generators (B, q, k): the mean over the batch of the sum over the
/// outputs of log(2 r), r the sum of the absolute generators; zero (with gradient zero) where r =
/// 0.
torch::Tensor volume_loss(const torch::Tensor &G);

/// The target r + (1 - terminated) gamma q of the rewards (B), flags (B) and values (B, 1).
torch::Tensor td_target(const torch::Tensor &reward, const torch::Tensor &terminated,
                        const torch::Tensor &q, double gamma);

/// target <- tau source + (1 - tau) target, parameter by parameter.
void soft_update(NeuralNetworkModule &target, const NeuralNetworkModule &source, double tau);

/// The loss of a critic on a batch against the targets (B, 1): half the mean squared error of
/// the value (or of the center of the value set), plus eta times the size of the value set over
/// the noise's scale for a set-based critic.
RlLoss critic_loss(const NeuralNetwork &critic, const Batch &batch, const torch::Tensor &target,
                   const Noise &noise, const CriticMethod &method);

/// The loss of an actor on the observations (B, n): minus the mean value of its action, or of its
/// action set over the noise ball plus eta times the set's size. Differentiate it in the actor's
/// parameters only.
RlLoss actor_loss(const NeuralNetwork &actor, const NeuralNetwork &critic,
                  const torch::Tensor &state, const Noise &noise, const ActorMethod &actor_method,
                  const CriticMethod &critic_method);

/// The observations (N, n) attacked within the noise ball:
/// `critic` is the target critic of the critic's input (state, action).
torch::Tensor attack_observation(const AttackActor &attack, const Noise &noise,
                                 const torch::Tensor &observation, const NeuralNetwork &actor,
                                 const NeuralNetwork &critic, torch::Generator &generator);

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
