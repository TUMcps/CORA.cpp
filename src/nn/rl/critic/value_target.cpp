// value_target - the values of the critic's target network
//
// The target network at the states and the actions side by side, without a graph (the
// temporal-difference targets).
//
// Syntax:
//           q = critic.value_target(state, action);
//
// Inputs:
//           state - the states (B, n)
//           action - the actions (B, m)
//
// Outputs:
//           q - the values (B, 1)
//
// See also: value, cora/nn/rl/critic.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA evaluates the target network in place in trainNetworkStep

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/critic.h"

#include "cora/global/backend/torch.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

torch::Tensor Critic::value_target(const torch::Tensor &state, const torch::Tensor &action) const {
    // 1. no gradient through the target
    torch::NoGradGuard no_grad;
    // 2. the target value
    return to_torch(target_network().evaluate(from_torch(torch::cat({state, action}, 1))));
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
