// critic - the constructor of Critic
//
// The network (state and action in, value out) becomes the parameters of a torch module of the
// agent's dtype and device, the target a copy of it, and the optimizer is torch's of the options.
//
// Syntax:
//           Critic critic(nn, options, tensor_options);
//
// Inputs:
//           nn - a dense chain (n + m -> 1)
//           options - CriticOptions
//           tensor_options - dtype and device
//
// Outputs:
//           critic - the critic
//
// See also: cora/nn/rl/critic.h, cora/nn/rl/actor.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Manuel Wendl
// CORA: nn/rl/@critic/critic.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/critic.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/train/optimizer.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

Critic::Critic(const NeuralNetwork &nn, const CriticOptions &options,
               const torch::TensorOptions &tensor_options)
    : module_(cast_network(nn, tensor_options)), target_(cast_network(nn, tensor_options)),
      options_(options), optimizer_(make_optimizer(module_->parameters(), options.optim)) {
    // 1. the network on the device
    module_->to(tensor_options.device());
    // 2. the target network on the device
    target_->to(tensor_options.device());
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
