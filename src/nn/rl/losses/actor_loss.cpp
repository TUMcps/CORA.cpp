// actor_loss - the loss of an actor on observations
//
// Minus the mean value of its action, or of its action set over the noise ball plus eta times
// the set's size. The set-based actor sends the generators of the action set through the critic
// with the weight (1 - omega) eta / noise and adds omega eta / noise times the size of the action
// set: the gradients that CORA's backpropZonotopeBatch combines by hand. The critic's value set
// size has the weight 1 in the gradient to the action's center, as CORA's getPolicyGradient.
//
// Syntax:
//           RlLoss l = actor_loss(actor, critic, state, noise, actor_method, critic_method);
//
// Inputs:
//           actor, critic - the networks
//           state - the observations (B, n)
//           noise - the noise ball of the observations
//           actor_method - PointActor, SetActor or AttackActor
//           critic_method - PointCritic or SetCritic
//
// Outputs:
//           l - the total, the center term and the size term
//
// See also: critic_loss, cora/nn/rl/losses.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@actor/train.m
// CORA: nn/rl/@critic/getPolicyGradient.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/losses.h"
#include "nn/rl/losses/private/priv_values.h"

#include "cora/global/error.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A scalar zero of the type of `like` (the size term of a point loss).
torch::Tensor aux_zeros_like_scalar(const torch::Tensor &like) {
    return torch::zeros({}, like.options());
}

} // namespace


// ===========================================  MAIN  =========================================== //

RlLoss actor_loss(const NeuralNetwork &actor, const NeuralNetwork &critic,
                  const torch::Tensor &state, const Noise &noise, const ActorMethod &actor_method,
                  const CriticMethod &critic_method) {
    // check inputs
    InputChecks checks;

    const auto *set_actor = std::get_if<SetActor>(&actor_method);
    const auto *set_critic = std::get_if<SetCritic>(&critic_method);
    if (set_critic && !set_actor)
        CORA_FAIL(Error::wrong_field_value,
                  "actor_loss: a set-based critic needs a set-based actor (SetActor)");
    if (!set_actor) {
        // the points: minus the mean value of the action
        const torch::Tensor a = priv_values(actor, state);
        const torch::Tensor center = -priv_values(critic, torch::cat({state, a}, 1)).mean();
        return {center, center, aux_zeros_like_scalar(center)};
    }
    // the action set over the noise ball of the observations
    const double scale = noise.scale();
    const torch::Tensor G0 = noise_generators(noise, state.size(1), state.size(0), state.options());
    const SetValue A = evaluate_set(actor, state, G0, set_actor->propagation);
    const torch::Tensor vol_a = volume_loss(A.G);
    if (!set_critic) {
        const torch::Tensor center = -priv_values(critic, torch::cat({state, A.c}, 1)).mean();
        const torch::Tensor vol = vol_a / scale;
        return {center + set_actor->eta * vol, center, vol};
    }
    // value set of the action set: sizes weighed (1 - omega) and omega, differentiated exactly
    const double s = (1.0 - set_actor->omega) * set_actor->eta / scale;
    const torch::Tensor G = torch::cat({pad_generators(G0, A.G.size(1)), A.G}, 2);
    const SetValue Q =
        evaluate_set(critic, torch::cat({state, A.c}, 1), G, set_critic->propagation);
    const torch::Tensor center = -Q.c.mean();
    const torch::Tensor total =
        center + s * volume_loss(Q.G) + set_actor->eta * set_actor->omega / scale * vol_a;
    return {total, center, vol_a / scale};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
