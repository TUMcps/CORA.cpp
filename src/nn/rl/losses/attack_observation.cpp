// attack_observation - observations attacked within the noise ball
//
// A random point (rand) or a random corner (extreme) of the noise ball around each observation, or,
// of `samples` Beta samples (naive: symmetric around the observation; grad: against the gradient of
// the critic's value), the one that the critic values least, if that is below the value without
// attack. No gradients are recorded. Raises Error::dimension_mismatch unless the observations are
// (N, n) of the actor's n.
//
// Syntax:
//           x = attack_observation(attack, noise, observation, actor, critic, generator);
//
// Inputs:
//           attack - AttackActor
//           noise - the noise ball
//           observation - the observations (N, n)
//           actor - the actor's network (n -> m)
//           critic - the network of the critic's input (state, action), the target critic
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
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/computeAdversarialAttack.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/noise.h"
#include "nn/rl/losses/private/priv_values.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <ATen/ATen.h>
#include <cstdint>
#include <string>

#include <limits>

namespace cora::nn::rl {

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


// The attacks ------------------------------------------------------------------------------------

/// A point (rand) or a corner (extreme) of the noise ball around each observation.
torch::Tensor aux_ball_point(const AttackActor &attack, const Noise &noise,
                             const torch::Tensor &observation, torch::Generator &generator) {
    const int64_t N = observation.size(0), n = observation.size(1);
    const torch::Tensor G0 = noise_generators(noise, n, 1, observation.options()).squeeze(0);
    const torch::Tensor u =
        torch::rand({N, G0.size(0)}, generator, observation.options().device(torch::kCPU));
    const torch::Tensor uniform = (2.0 * u - 1.0).to(observation.device());
    if (attack.kind == AttackActor::Kind::rand) {
        return observation + uniform.matmul(G0);
    }
    return observation + uniform.sign().matmul(G0);
}

/// The I samples around each observation (N, I, n): symmetric around it (naive), or against the
/// gradient of the value with respect to the observation (grad).
torch::Tensor aux_samples(const AttackActor &attack, double epsilon,
                          const torch::Tensor &observation, const torch::Tensor &a_star,
                          const torch::Tensor &q_star, const NeuralNetwork &critic,
                          torch::Generator &generator) {
    const int64_t N = observation.size(0), n = observation.size(1), I = attack.samples;
    const torch::Tensor b = aux_beta(attack, {N, I, n}, observation, generator);
    // symmetric around the observation: (2 b - 1) epsilon of the Beta sample b
    if (attack.kind == AttackActor::Kind::naive) {
        return observation.unsqueeze(1) + (2.0 * b - 1.0) * epsilon;
    }
    // against the gradient of the value with respect to the observation, normalized
    const torch::Tensor x = torch::cat({observation, a_star}, 1);
    const torch::Tensor grad =
        to_torch(critic.backprop(from_torch(x), from_torch(torch::ones_like(q_star))))
            .slice(1, 0, n);
    const torch::Tensor direction =
        grad / grad.norm(2, 1, true).clamp_min(std::numeric_limits<double>::min());
    return observation.unsqueeze(1) - b * direction.unsqueeze(1) * epsilon;
}

/// Naive and grad: the sample that the critic values least, if below the value without attack.
torch::Tensor aux_least_valued(const AttackActor &attack, const Noise &noise,
                               const torch::Tensor &observation, const NeuralNetwork &actor,
                               const NeuralNetwork &critic, torch::Generator &generator) {
    const int64_t N = observation.size(0), n = observation.size(1), I = attack.samples;
    const torch::Tensor a_star = priv_values(actor, observation);
    const torch::Tensor q_star = priv_values(critic, torch::cat({observation, a_star}, 1));
    const torch::Tensor samples =
        aux_samples(attack, noise.scale(), observation, a_star, q_star, critic, generator);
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


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of attack_observation are wrong.
void aux_check_inputs(const torch::Tensor &observation, const NeuralNetwork &actor) {
    if (!(observation.dim() == 2 && observation.size(1) == actor.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("attack_observation: the observations are (N, n) of the actor's n"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor attack_observation(const AttackActor &attack, const Noise &noise,
                                 const torch::Tensor &observation, const NeuralNetwork &actor,
                                 const NeuralNetwork &critic, torch::Generator &generator) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(observation, actor);
    }

    // 1. the attack takes no gradients
    torch::NoGradGuard no_grad;
    // 2. a point (rand) or a corner (extreme) of the ball
    if (attack.kind == AttackActor::Kind::rand || attack.kind == AttackActor::Kind::extreme) {
        return aux_ball_point(attack, noise, observation, generator);
    }
    // 3. naive and grad: the sample that the critic values least, if below the value without attack
    return aux_least_valued(attack, noise, observation, actor, critic, generator);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
