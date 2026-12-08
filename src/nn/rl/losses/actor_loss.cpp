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
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@actor/train.m
// CORA: nn/rl/@critic/getPolicyGradient.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options.h"
#include "nn/rl/losses/private/priv_values.h"

#include "cora/global/error.h"

#include <variant>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A scalar zero of the type of `like` (the size term of a point loss).
torch::Tensor aux_zeros_like_scalar(const torch::Tensor &like) {
    return torch::zeros({}, like.options());
}

/// The loss of a point actor: minus the mean value of the action at the points.
RlLoss aux_point_loss(const NeuralNetwork &actor, const NeuralNetwork &critic,
                      const torch::Tensor &state) {
    const torch::Tensor a = priv_values(actor, state);
    const torch::Tensor center = -priv_values(critic, torch::cat({state, a}, 1)).mean();
    return {center, center, aux_zeros_like_scalar(center)};
}

/// The loss of a set actor with a point critic: minus the mean value of the action set's center,
/// and the size of the action set.
RlLoss aux_action_set_loss(const NeuralNetwork &actor, const NeuralNetwork &critic,
                           const torch::Tensor &state, const Noise &noise, const SetActor &set) {
    const double scale = noise.scale();
    const torch::Tensor G0 = noise_generators(noise, state.size(1), state.size(0), state.options());
    const SetValue A = evaluate_set(actor, state, G0, set.propagation);
    const torch::Tensor vol_a = volume_loss(A.G);
    const torch::Tensor center = -priv_values(critic, torch::cat({state, A.c}, 1)).mean();
    const torch::Tensor vol = vol_a / scale;
    return {center + set.eta * vol, center, vol};
}

/// The loss of a set actor with a set critic: the value set of the action set, sizes weighed
/// (1 - omega) and omega, differentiated exactly.
RlLoss aux_value_set_loss(const NeuralNetwork &actor, const NeuralNetwork &critic,
                          const torch::Tensor &state, const Noise &noise, const SetActor &set,
                          const SetCritic &set_critic) {
    const double scale = noise.scale();
    const torch::Tensor G0 = noise_generators(noise, state.size(1), state.size(0), state.options());
    const SetValue A = evaluate_set(actor, state, G0, set.propagation);
    const torch::Tensor vol_a = volume_loss(A.G);
    const double s = (1.0 - set.omega) * set.eta / scale;
    const torch::Tensor G = torch::cat({pad_generators(G0, A.G.size(1)), A.G}, 2);
    const SetValue Q = evaluate_set(critic, torch::cat({state, A.c}, 1), G, set_critic.propagation);
    const torch::Tensor center = -Q.c.mean();
    const torch::Tensor total = center + s * volume_loss(Q.G) + set.eta * set.omega / scale * vol_a;
    return {total, center, vol_a / scale};
}

/// Raises if a set-based critic has no set-based actor.
void aux_check_methods(const ActorMethod &actor_method, const CriticMethod &critic_method) {
    if (!(!std::holds_alternative<SetCritic>(critic_method) ||
          std::holds_alternative<SetActor>(actor_method))) {
        CORA_FAIL(Error::wrong_field_value,
                  "actor_loss: a set-based critic needs a set-based actor (SetActor)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

RlLoss actor_loss(const NeuralNetwork &actor, const NeuralNetwork &critic,
                  const torch::Tensor &state, const Noise &noise, const ActorMethod &actor_method,
                  const CriticMethod &critic_method) {
    // check inputs
    InputChecks checks;

    // 1. fail for a set-based critic without a set-based actor
    aux_check_methods(actor_method, critic_method);
    // 2. the set-based actor, if any
    const auto *set_actor = std::get_if<SetActor>(&actor_method);
    // 3. the points: minus the mean value of the action
    if (!set_actor) {
        return aux_point_loss(actor, critic, state);
    }
    // 4. the set-based critic, if any
    const auto *set_critic = std::get_if<SetCritic>(&critic_method);
    // 5. the action set, valued by points or by a value set
    return set_critic ? aux_value_set_loss(actor, critic, state, noise, *set_actor, *set_critic)
                      : aux_action_set_loss(actor, critic, state, noise, *set_actor);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
