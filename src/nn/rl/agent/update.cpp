// update - one training step of the agent on a batch
//
// A batch from the buffer, the targets of the target networks computed without a graph, the
// critics fitted to them, then (TD3: every policy_delay steps) the actor trained to raise the
// first critic's value of its action, and the target networks following the networks. The
// gradient reaches the critics through their own loss and the actor through the first critic.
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
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m
// CORA: nn/rl/agents/agentTD3.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/actor.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/agent/private/priv_thread_scope.h"

#include "cora/global/error.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The critics trained on the same targets; the loss recorded is their mean. The actor's losses
/// start at zero.
UpdateResult aux_train_critics(const std::vector<std::unique_ptr<Critic>> &critics,
                               const Batch &batch, const torch::Tensor &target,
                               const AgentOptions &options,
                               const torch::TensorOptions &tensor_options) {
    UpdateResult out;
    out.critic_center = torch::zeros({}, tensor_options);
    out.critic_vol = torch::zeros({}, tensor_options);
    for (const auto &critic : critics) {
        const RlLoss l = critic->train(batch, target, options.noise);
        out.critic_center = out.critic_center + l.center.detach() / double(critics.size());
        out.critic_vol = out.critic_vol + l.vol.detach() / double(critics.size());
    }
    out.actor_center = torch::zeros({}, tensor_options);
    out.actor_vol = torch::zeros({}, tensor_options);
    return out;
}

/// The actor trained on the first critic's values; the targets follow the networks.
void aux_train_actor(Actor &actor, const std::vector<std::unique_ptr<Critic>> &critics,
                     const Batch &batch, const AgentOptions &options, UpdateResult &out) {
    const RlLoss l = actor.train(*critics.front(), batch.state, options.noise);
    out.actor_center = l.center.detach();
    out.actor_vol = l.vol.detach();
    out.actor_updated = true;
    // the targets follow the networks
    for (const auto &critic : critics) {
        critic->update_target(options.tau);
    }
    actor.update_target(options.tau);
}

/// Raises if the buffer holds fewer transitions than a batch.
void aux_check_ready(bool ready, int64_t batch_size) {
    if (!(ready)) {
        CORA_FAIL(Error::wrong_value, "Agent::update: the buffer holds fewer than batch_size = " +
                                          std::to_string(batch_size) + " transitions");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

UpdateResult Agent::update() {
    // check inputs
    InputChecks checks;

    // 1. fail if the buffer holds too few transitions
    aux_check_ready(ready(), options_.batch_size);
    // 2. the threads of the update
    const ThreadScope threads(options_.threads);
    // 3. a batch of the buffer
    const Batch batch = buffer_->sample(options_.batch_size);
    // 4. the targets of the critics
    const torch::Tensor target = target_values(batch);
    // 5. the critics on the same targets
    UpdateResult out = aux_train_critics(critics_, batch, target, options_, tensor_options_);
    // 6. one more update
    ++updates_;
    // 7. the actor, if it is due
    if (update_actor()) {
        aux_train_actor(*actor_, critics_, batch, options_, out);
    }
    // 8. the losses of the update
    return out;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
