// act_target - the actions of the actor's target network
//
// The target network evaluated at the observations on the device, without a graph (the targets
// of the critics' training).
//
// Syntax:
//           a = actor.act_target(observation);
//
// Inputs:
//           observation - the observations (B, n)
//
// Outputs:
//           a - the actions (B, m)
//
// See also: act, cora/nn/rl/actor.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA evaluates the target network in place in trainNetworkStep

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/actor.h"

#include "cora/global/backend/torch.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

torch::Tensor Actor::act_target(const torch::Tensor &observation) const {
    // 1. no gradient through the target
    torch::NoGradGuard no_grad;
    // 2. the target action
    return to_torch(target_network().evaluate(from_torch(observation)));
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
