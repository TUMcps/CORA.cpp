// explore - the action executed while training
//
// The actor's action at the observation (attacked within the noise ball for an adversarial
// actor) plus `factor` times the exploration noise, clamped to [-1, 1] if the actor's last layer
// has an activation: the action of CORA's training loop.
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
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"

#include "cora/global/error.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

torch::Tensor Agent::explore(const torch::Tensor &observation, const torch::Tensor &noise,
                             double factor) {
    detail::Entry entry;
    // the sizes are read only when the checks run
    CORA_CHECK(observation.dim() == 2 && observation.size(1) == actor_->network().input_dim() &&
                   noise.dim() == 2 && noise.size(0) == observation.size(0) &&
                   noise.size(1) == actor_->network().output_dim(),
               Error::dimension_mismatch, [] {
                   return std::string(
                       "Agent::explore: the observations are (N, n) and the noise (N, m)");
               });
    torch::NoGradGuard no_grad;
    torch::Tensor x = observation.to(tensor_options_);
    // an adversarial actor acts on the attacked observation (of the first critic's target)
    if (const auto *attack = std::get_if<AttackActor>(&options_.actor.method))
        x = attack_observation(*attack, options_.noise, x, actor_->network(),
                               critics_.front()->target_network(), generator_);
    torch::Tensor a = actor_->act(x) + factor * noise.to(tensor_options_);
    return actor_->bounded() ? a.clamp(-1.0, 1.0) : a;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
