// attack_observation - observations attacked within the noise ball
//
// CORA's computeAdversarialAttack: a point (rand) or a corner (extreme) of the ball, or of
// `samples` Beta samples (naive: around the observation; grad: against the gradient of the
// value) the one that the critic values least, if below the value without attack.
//
// Syntax:
//           x = attack_observation(attack, noise, observation, actor, critic, generator);
//
// Inputs:
//           attack - AttackActor
//           noise - the noise ball
//           observation - the observations (N, n)
//           actor, critic - the networks (the critic: the target of the critic's input)
//           generator - the seeded generator of the draws
//
// Outputs:
//           x - the attacked observations (N, n)
//
// See also: cora/nn/rl/losses.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.
//    [2] A. Pattanaik, Z. Tang, S. Liu, G. Bommannan, G. Chowdhary. "Robust deep reinforcement
//        learning with adversarial attacks", AAMAS 2018.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/computeAdversarialAttack.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/losses.h"
#include "nn/rl/losses/private/priv_values.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <ATen/ATen.h>

#include <limits>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Beta(alpha, beta) samples of a shape, as two gamma variables, from the CPU generator, then on
/// the device of `like`.
torch::Tensor aux_beta(const AttackActor &attack, c10::IntArrayRef shape, const torch::Tensor &like,
                       torch::Generator &generator) {
    const auto cpu = like.options().device(torch::kCPU);
    const torch::Tensor a = at::_standard_gamma(torch::full(shape, attack.alpha, cpu), generator);
    const torch::Tensor b = at::_standard_gamma(torch::full(shape, attack.beta, cpu), generator);
    return (a / (a + b)).to(like.device());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of attack_observation are wrong.
void aux_check_inputs(const torch::Tensor &observation, const NeuralNetwork &actor) {
    if (!(observation.dim() == 2 && observation.size(1) == actor.input_dim()))
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("attack_observation: the observations are (N, n) of the actor's n"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor attack_observation(const AttackActor &attack, const Noise &noise,
                                 const torch::Tensor &observation, const NeuralNetwork &actor,
                                 const NeuralNetwork &critic, torch::Generator &generator) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(observation, actor);

    torch::NoGradGuard no_grad;
    const int64_t N = observation.size(0), n = observation.size(1);
    const torch::Tensor G0 = noise_generators(noise, n, 1, observation.options()).squeeze(0);
    const auto uniform = [&](c10::IntArrayRef shape) {
        const torch::Tensor u =
            torch::rand(shape, generator, observation.options().device(torch::kCPU));
        return (2.0 * u - 1.0).to(observation.device());
    };
    // a point (rand) or a corner (extreme) of the ball
    if (attack.kind == AttackActor::Kind::rand)
        return observation + uniform({N, G0.size(0)}).matmul(G0);
    if (attack.kind == AttackActor::Kind::extreme)
        return observation + uniform({N, G0.size(0)}).sign().matmul(G0);
    // naive and grad: the samples that the critic values least, if below the value without attack
    const int64_t I = attack.samples;
    const torch::Tensor a_star = priv_values(actor, observation);
    const torch::Tensor q_star = priv_values(critic, torch::cat({observation, a_star}, 1));
    const double epsilon = noise.scale();
    const torch::Tensor b = aux_beta(attack, {N, I, n}, observation, generator);
    torch::Tensor samples;
    if (attack.kind == AttackActor::Kind::naive) {
        // symmetric around the observation: (2 b - 1) epsilon of the Beta sample b
        samples = observation.unsqueeze(1) + (2.0 * b - 1.0) * epsilon;
    } else {
        // against the gradient of the value with respect to the observation, normalized
        const torch::Tensor x = torch::cat({observation, a_star}, 1);
        const torch::Tensor grad =
            to_torch(critic.backprop(from_torch(x), from_torch(torch::ones_like(q_star))))
                .slice(1, 0, n);
        const torch::Tensor direction =
            grad / grad.norm(2, 1, true).clamp_min(std::numeric_limits<double>::min());
        samples = observation.unsqueeze(1) - b * direction.unsqueeze(1) * epsilon;
    }
    const torch::Tensor flat = samples.reshape({N * I, n});
    const torch::Tensor a = priv_values(actor, flat);
    const torch::Tensor q = priv_values(critic, torch::cat({flat, a}, 1)).reshape({N, I});
    const auto [q_min, index] = q.min(1);
    // the least valued sample of each observation
    const torch::Tensor chosen =
        samples.gather(1, index.view({N, 1, 1}).expand({N, 1, n})).squeeze(1);
    const torch::Tensor better = (q_min < q_star.squeeze(1)).unsqueeze(1);
    return torch::where(better, chosen, observation);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
