// act_set - the action sets of a set-based actor
//
// The output set of the actor over the noise ball of the observations, propagated as a batch
// of zonotopes: what a set-based critic stores and is trained on.
//
// Syntax:
//           SetValue A = agent.act_set(observation);
//
// Inputs:
//           observation - the observations (N, n)
//
// Outputs:
//           A - the centers (N, m) and generators (N, q, m)
//
// See also: observe, cora/nn/rl/agent.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA propagates the action set in place where it stores a transition

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"

#include "cora/global/error.h"

#include <string>
#include <variant>

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

SetValue Agent::act_set(const torch::Tensor &observation) const {
    // 1. the set actor of the options
    const auto *set = std::get_if<SetActor>(&options_.actor.method);
    // 2. fail if the agent has no set actor
    if (!(set)) {
        CORA_FAIL(Error::wrong_field_value,
                  std::string("Agent::act_set: the actor is not set-based"));
    }
    // 3. no gradient for acting
    torch::NoGradGuard no_grad;
    // 4. the observations on the device
    const torch::Tensor x = observation.to(tensor_options_);
    // 5. the action sets at the observations
    return evaluate_set(actor_->network(), x,
                        noise_generators(options_.noise, x.size(1), x.size(0), tensor_options_),
                        set->propagation);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
