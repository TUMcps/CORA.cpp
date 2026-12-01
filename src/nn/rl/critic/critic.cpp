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
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@critic/critic.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/critic.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Critic::Critic(const NeuralNetwork &nn, const CriticOptions &options,
               const torch::TensorOptions &tensor_options)
    : module_(cast_network(nn, tensor_options)), target_(cast_network(nn, tensor_options)),
      options_(options), optimizer_(make_optimizer(module_->parameters(), options.optim)) {
    module_->to(tensor_options.device());
    target_->to(tensor_options.device());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
