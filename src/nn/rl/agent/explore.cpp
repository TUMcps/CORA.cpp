// explore - the action executed while training
//
// The actor's action at the observation (attacked within the noise ball for an adversarial
// actor) plus `factor` times the exploration noise, clamped to [-1, 1] if the actor's last layer
// has an activation. This is the action that the training loop executes and stores.
//
// Syntax:
//           a = agent.explore(observation, noise, factor);
//
// Inputs:
//           observation - the observations (N, n)
//           noise - the exploration noise (N, m)
//           factor - the factor of the noise
//
// Outputs:
//           a - the actions (N, m)
//
// See also: next_exploration, train, cora/nn/rl/agent.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"

#include "cora/global/error.h"

#include <string>
#include <variant>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Agent::explore are wrong: the observations (N, n), the noise (N, m).
void aux_check_inputs(const torch::Tensor &observation, const torch::Tensor &noise,
                      const NeuralNetwork &actor) {
    if (!(observation.dim() == 2 && observation.size(1) == actor.input_dim() && noise.dim() == 2 &&
          noise.size(0) == observation.size(0) && noise.size(1) == actor.output_dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("Agent::explore: the observations are (N, n) and the noise (N, m)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor Agent::explore(const torch::Tensor &observation, const torch::Tensor &noise,
                             double factor) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(observation, noise, actor_->network());
    }

    // 1. no gradient for acting
    torch::NoGradGuard no_grad;
    // 2. the observations on the device
    torch::Tensor x = observation.to(tensor_options_);
    // 3. an adversarial actor acts on the attacked observation (of the first critic's target)
    if (const auto *attack = std::get_if<AttackActor>(&options_.actor.method)) {
        x = attack_observation(*attack, options_.noise, x, actor_->network(),
                               critics_.front()->target_network(), generator_);
    }
    // 4. the action with the noise
    torch::Tensor a = actor_->act(x) + factor * noise.to(tensor_options_);
    // 5. the clamp to the unit box if bounded
    return actor_->bounded() ? a.clamp(-1.0, 1.0) : a;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
