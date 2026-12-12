// observe - stores transitions in the replay buffer
//
// The rows on the agent's device; for a set-based critic the action stored is the center of the
// actor's set at the state with its generators, not the action executed with the noise.
//
// Syntax:
//           agent.observe(state, action, reward, next_state, terminated);
//
// Inputs:
//           state - the states (N, n)
//           action - the actions (N, m)
//           reward - the rewards (N)
//           next_state - the next states (N, n)
//           terminated - whether the episode ended, 0 or 1 (N)
//
// Outputs:
//           agent - with the transitions stored
//
// See also: train, cora/nn/rl/replay_buffer.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/replay_buffer.h"

#include <variant>


namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

void Agent::observe(const torch::Tensor &state, const torch::Tensor &action,
                    const torch::Tensor &reward, const torch::Tensor &next_state,
                    const torch::Tensor &terminated) {
    // check inputs
    InputChecks checks;

    // 1. the transition
    ReplayTransition t{state.to(tensor_options_), action.to(tensor_options_),
                       reward.to(tensor_options_), next_state.to(tensor_options_),
                       terminated.to(tensor_options_)};
    // 2. a set-based critic stores the actor's set, its center, not the noisy action
    if (std::holds_alternative<SetCritic>(options_.critic.method)) {
        const SetValue A = act_set(t.state);
        t.action = A.c;
        t.action_gens = A.G;
    }
    // 3. store it
    buffer_->add(t);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
