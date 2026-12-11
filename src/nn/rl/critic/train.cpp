// train - one optimizer step of the critic on a batch
//
// critic_loss against the temporal-difference targets, backward, and torch's optimizer step; the
// weight eta of the size of the value set is scaled by the ramp.
//
// Syntax:
//           l = critic.train(batch, target, noise);
//
// Inputs:
//           batch - transitions of the replay buffer
//           target - the targets (B, 1)
//           noise - the noise ball of the states
//
// Outputs:
//           l - the loss of the step
//
// See also: critic_loss, cora/nn/rl/critic.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@critic/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/noise.h"
#include "cora/nn/rl/replay_buffer.h"

#include <variant>


namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

RlLoss Critic::train(const Batch &batch, const torch::Tensor &target, const Noise &noise) {
    // check inputs
    InputChecks checks;

    // 1. the weight of the size of the value set, scaled by the ramp
    CriticMethod method = options_.method;
    // 2. the weight of the set loss
    if (auto *set = std::get_if<SetCritic>(&method)) {
        set->eta *= weight_scale_;
    }
    // 3. the loss
    const RlLoss loss = critic_loss(network(), batch, target, noise, method);
    // 4. reset the gradients
    optimizer_->zero_grad();
    // 5. backpropagate the loss
    loss.total.backward();
    // 6. update the parameters
    optimizer_->step();
    // 7. the loss
    return loss;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
