// critic_loss - the loss of a critic on a batch
//
// Half the mean squared error of the value (or of the center of the value set) against the
// targets, plus eta times the size of the value set over the noise's scale for a set-based
// critic: the state's noise ball and the action's set over the same generators.
//
// Syntax:
//           RlLoss l = critic_loss(critic, batch, target, noise, method);
//
// Inputs:
//           critic - the critic's network
//           batch - transitions of the replay buffer
//           target - the targets (B, 1)
//           noise - the noise ball of the states
//           method - PointCritic or SetCritic
//
// Outputs:
//           l - the total, the center term and the size term
//
// See also: actor_loss, cora/nn/rl/losses.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@critic/train.m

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

RlLoss critic_loss(const NeuralNetwork &critic, const Batch &batch, const torch::Tensor &target,
                   const Noise &noise, const CriticMethod &method) {
    // check inputs
    InputChecks checks;

    const torch::Tensor input = torch::cat({batch.state, batch.action}, 1);
    const double B = double(batch.state.size(0));
    const auto *set = std::get_if<SetCritic>(&method);
    if (!set) {
        // the value at the points: half the squared error
        const torch::Tensor center = 0.5 / B * (target - priv_values(critic, input)).square().sum();
        return {center, center, aux_zeros_like_scalar(center)};
    }
    if (!batch.action_gens.defined())
        CORA_FAIL(Error::wrong_value,
                  "critic_loss: a set-based critic needs the generators of the actions "
                  "(Batch::action_gens)");
    // the state's noise ball and the action's set, over the same generators
    const int64_t q = batch.action_gens.size(1);
    const torch::Tensor G0 =
        noise_generators(noise, batch.state.size(1), batch.state.size(0), batch.state.options());
    const torch::Tensor G = torch::cat({pad_generators(G0, q), batch.action_gens}, 2);
    const SetValue Y = evaluate_set(critic, input, G, set->propagation);
    const torch::Tensor center = 0.5 / B * (target - Y.c).square().sum();
    const torch::Tensor vol = volume_loss(Y.G) / noise.scale();
    return {center + set->eta * vol, center, vol};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
