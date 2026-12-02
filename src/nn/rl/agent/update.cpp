// update - one training step of the agent on a batch
//
// A batch from the buffer, the targets of the target networks without a graph, the critics on
// them, then (TD3: every policy_delay steps) the actor against the first critic and the targets
// following the networks: CORA's trainNetworkStep of agentDDPG and agentTD3.
//
// Syntax:
//           UpdateResult u = agent.update();
//
// Inputs:
//           agent - an agent whose buffer has a batch
//
// Outputs:
//           u - the losses of the critics and of the actor
//
// See also: train, cora/nn/rl/agent.h
//
// References:
//    [1] T. Lillicrap et al. "Continuous control with deep reinforcement learning", ICLR 2016.
//    [2] S. Fujimoto, H. van Hoof, D. Meger. "Addressing function approximation error in
//        actor-critic methods", ICML 2018.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m
// CORA: nn/rl/agents/agentTD3.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"
#include "nn/rl/agent/private/priv_thread_scope.h"

#include "cora/global/error.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

UpdateResult Agent::update() {
    // check inputs
    InputChecks checks;

    if (!(ready()))
        CORA_FAIL(Error::wrong_value, "Agent::update: the buffer holds fewer than batch_size = " +
                                          std::to_string(options_.batch_size) + " transitions");
    const ThreadScope threads(options_.threads);
    const Batch batch = buffer_->sample(options_.batch_size);
    const torch::Tensor target = target_values(batch);
    // the critics on the same targets; the loss recorded is their mean
    UpdateResult out;
    out.critic_center = torch::zeros({}, tensor_options_);
    out.critic_vol = torch::zeros({}, tensor_options_);
    for (auto &critic : critics_) {
        const RlLoss l = critic->train(batch, target, options_.noise);
        out.critic_center = out.critic_center + l.center.detach() / double(critics_.size());
        out.critic_vol = out.critic_vol + l.vol.detach() / double(critics_.size());
    }
    ++updates_;
    out.actor_center = torch::zeros({}, tensor_options_);
    out.actor_vol = torch::zeros({}, tensor_options_);
    if (update_actor()) {
        const RlLoss l = actor_->train(*critics_.front(), batch.state, options_.noise);
        out.actor_center = l.center.detach();
        out.actor_vol = l.vol.detach();
        out.actor_updated = true;
        // the targets follow the networks
        for (auto &critic : critics_) critic->update_target(options_.tau);
        actor_->update_target(options_.tau);
    }
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
