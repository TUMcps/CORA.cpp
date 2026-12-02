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
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@actor/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/actor.h"

#include "cora/global/error.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

RlLoss Actor::train(const Critic &critic, const torch::Tensor &state, const Noise &noise) {
    // check inputs
    InputChecks checks;

    // the weights of the sizes of the sets, scaled by the ramp
    ActorMethod method = options_.method;
    if (auto *set = std::get_if<SetActor>(&method)) set->eta *= weight_scale_;
    const RlLoss loss =
        actor_loss(network(), critic.network(), state, noise, method, critic.options().method);
    // only the actor's parameters are differentiated
    const std::vector<torch::Tensor> params = module_->parameters();
    const std::vector<torch::Tensor> grads =
        torch::autograd::grad({loss.total}, params, {}, false, false, true);
    optimizer_->zero_grad(true);
    for (std::size_t k = 0; k < params.size(); ++k)
        params[k].mutable_grad() =
            grads[k].defined() ? grads[k].detach().clone() : torch::zeros_like(params[k]);
    optimizer_->step();
    return loss;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
