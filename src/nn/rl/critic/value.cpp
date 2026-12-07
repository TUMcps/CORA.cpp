// value - the values of actions at states
//
// The network at the states and the actions side by side (B, n + m), without a graph.
//
// Syntax:
//           q = critic.value(state, action);
//
// Inputs:
//           state - the states (B, n)
//           action - the actions (B, m)
//
// Outputs:
//           q - the values (B, 1)
//
// See also: value_target, cora/nn/rl/critic.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA evaluates the critic's network in place, it has no value

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/critic.h"

#include "cora/global/backend/torch.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

torch::Tensor Critic::value(const torch::Tensor &state, const torch::Tensor &action) const {
    // 1. acting records no graph
    torch::NoGradGuard no_grad;
    // 2. the value of the action in the state
    return to_torch(network().evaluate(from_torch(torch::cat({state, action}, 1))));
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
