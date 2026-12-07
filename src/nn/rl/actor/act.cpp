// act - the actions of the actor at observations
//
// The network evaluated at the observations on the device, without a graph.
//
// Syntax:
//           a = actor.act(observation);
//
// Inputs:
//           observation - the observations (B, n)
//
// Outputs:
//           a - the actions (B, m)
//
// See also: act_target, cora/nn/rl/actor.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA evaluates the actor's network in place, it has no act

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/actor.h"

#include "cora/global/backend/torch.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

torch::Tensor Actor::act(const torch::Tensor &observation) const {
    // 1. acting records no graph
    torch::NoGradGuard no_grad;
    // 2. the action at the observation
    return to_torch(network().evaluate(from_torch(observation)));
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
