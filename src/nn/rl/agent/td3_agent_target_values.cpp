// td3_agent_target_values - the temporal-difference targets of TD3
//
// The smaller of the two target critics at the target actor's action, smoothed by noise on the
// next observation (CORA) or clipped noise on the action (Fujimoto).
//
// Syntax:
//           td3_agent_target_values() - Td3Agent::target_values, e.g.
//           y = agent.target_values(batch);
//
// Inputs:
//           batch - transitions of the replay buffer
//
// Outputs:
//           y - the targets (B, 1)
//
// See also: ddpg_agent_target_values, update, cora/nn/rl/agent.h
//
// References:
//    [1] S. Fujimoto, H. van Hoof, D. Meger. "Addressing function approximation error in
//        actor-critic methods", ICML 2018.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentTD3.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/agent/private/priv_randn.h"

#include "cora/global/error.h"

#include <cstdint>
#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Td3Agent::target_values are wrong.
void aux_check_inputs(const Batch &batch, int64_t n) {
    if (!(batch.next_state.dim() == 2 && batch.next_state.size(1) == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("Td3Agent::target_values: the next states are (B, n)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor Td3Agent::target_values(const Batch &batch) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(batch, actor_->network().input_dim());
    }

    // 1. no gradient through the targets
    torch::NoGradGuard no_grad;
    // 2. start from the next states
    torch::Tensor s = batch.next_state;
    // 3. the observation noise, if targeted
    if (td3_.target_noise_on == TargetNoise::observation) {
        // CORA: the smoothing noise is added to the next observation of the batch
        s = s + priv_randn(s.sizes(), generator_, tensor_options_) * td3_.target_noise;
    }
    // 4. the target actor's actions
    torch::Tensor a = actor_->act_target(s);
    // 5. the action noise, if targeted
    if (td3_.target_noise_on == TargetNoise::action) {
        // Fujimoto: clipped noise on the action
        const torch::Tensor w = priv_randn(a.sizes(), generator_, tensor_options_);
        a = (a + (w * td3_.target_noise).clamp(-td3_.target_clip, td3_.target_clip))
                .clamp(-1.0, 1.0);
    }
    // 6. the smaller of the two critics
    const torch::Tensor q =
        torch::min(critics_[0]->value_target(s, a), critics_[1]->value_target(s, a));
    // 7. the TD target
    return td_target(batch.reward, batch.terminated, q, options_.gamma);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
