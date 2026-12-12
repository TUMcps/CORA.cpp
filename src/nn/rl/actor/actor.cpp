// actor - the constructor of Actor
//
// The network becomes the parameters of a torch module of the agent's dtype and device, the
// target a copy of it, and the optimizer is torch's of the options.
//
// Syntax:
//           Actor actor(nn, options, tensor_options);
//
// Inputs:
//           nn - a dense chain (n -> m)
//           options - ActorOptions
//           tensor_options - dtype and device
//
// Outputs:
//           actor - the actor
//
// See also: cora/nn/rl/actor.h, cora/nn/rl/critic.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Manuel Wendl
// CORA: nn/rl/@actor/actor.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/actor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/train/optimizer.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

Actor::Actor(const NeuralNetwork &nn, const ActorOptions &options,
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
