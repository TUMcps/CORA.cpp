// ddpg_agent_target_values - the temporal-difference targets of DDPG
//
// The target critic at the target actor's action in the next state: r + (1 - done) gamma Q'.
//
// Syntax:
//           ddpg_agent_target_values() - DdpgAgent::target_values, e.g.
//           y = agent.target_values(batch);
//
// Inputs:
//           batch - transitions of the replay buffer
//
// Outputs:
//           y - the targets (B, 1)
//
// See also: td3_agent_target_values, update, cora/nn/rl/agent.h
//
// References:
//    [1] T. Lillicrap et al. "Continuous control with deep reinforcement learning", ICLR 2016.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/replay_buffer.h"

#include "cora/global/error.h"

#include <cstdint>
#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of DdpgAgent::target_values are wrong.
void aux_check_inputs(const Batch &batch, int64_t n) {
    if (!(batch.next_state.dim() == 2 && batch.next_state.size(1) == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("DdpgAgent::target_values: the next states are (B, n)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor DdpgAgent::target_values(const Batch &batch) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(batch, actor_->network().input_dim());
    }

    // 1. no gradient through the targets
    torch::NoGradGuard no_grad;
    // 2. the target critic at the target actor's action in the next state
    const torch::Tensor a = actor_->act_target(batch.next_state);
    // 3. the target critic's value
    const torch::Tensor q = critics_[0]->value_target(batch.next_state, a);
    // 4. the TD target
    return td_target(batch.reward, batch.terminated, q, options_.gamma);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
