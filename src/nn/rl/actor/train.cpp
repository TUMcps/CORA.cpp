// train - one optimizer step of the actor against a critic
//
// The step differentiates the loss with respect to the actor's own parameters only
// (autograd::grad), so that the critic that the loss passes through keeps its gradients clean,
// and then lets torch's optimizer step. The weights eta of the set sizes are scaled by the ramp.
//
// Syntax:
//           l = actor.train(critic, state, noise);
//
// Inputs:
//           critic - the critic the loss passes through
//           state - the observations (B, n)
//           noise - the noise ball of the observations
//
// Outputs:
//           l - the loss of the step
//
// See also: actor_loss, cora/nn/rl/actor.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@actor/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/actor.h"
#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/noise.h"

#include <cstddef>
#include <variant>
#include <vector>


namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The method with the weight of the size of the action set scaled by the ramp.
ActorMethod aux_scaled_method(const ActorMethod &given, double weight_scale) {
    ActorMethod method = given;
    if (auto *set = std::get_if<SetActor>(&method)) {
        set->eta *= weight_scale;
    }
    return method;
}

/// The gradients as those of the parameters (zero where the loss does not reach them).
void aux_set_gradients(const std::vector<torch::Tensor> &params,
                       const std::vector<torch::Tensor> &grads) {
    for (std::size_t k = 0; k < params.size(); ++k) {
        params[k].mutable_grad() =
            grads[k].defined() ? grads[k].detach().clone() : torch::zeros_like(params[k]);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

RlLoss Actor::train(const Critic &critic, const torch::Tensor &state, const Noise &noise) {
    // check inputs
    InputChecks checks;

    // 1. the weights of the sizes of the sets, scaled by the ramp
    const ActorMethod method = aux_scaled_method(options_.method, weight_scale_);
    // 2. the loss against the critic
    const RlLoss loss =
        actor_loss(network(), critic.network(), state, noise, method, critic.options().method);
    // 3. only the actor's parameters are differentiated
    const std::vector<torch::Tensor> params = module_->parameters();
    // 4. their gradients
    const std::vector<torch::Tensor> grads =
        torch::autograd::grad({loss.total}, params, {}, false, false, true);
    // 5. the gradients cleared
    optimizer_->zero_grad(true);
    // 6. the gradients of the loss
    aux_set_gradients(params, grads);
    // 7. the step
    optimizer_->step();
    // 8. the loss of the step
    return loss;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
