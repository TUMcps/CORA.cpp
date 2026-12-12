// action_generators - the generators of the action set of one observation
//
// The number of generators (with the approximation errors) of the output set of a set-based
// actor over the noise ball, 0 for another actor: the rows that the replay buffer preallocates.
//
// Syntax:
//           q = actor.action_generators(noise);
//
// Inputs:
//           noise - the noise ball of the observations
//
// Outputs:
//           q - the generators of an action set
//
// See also: cora/nn/rl/replay_buffer.h, cora/nn/rl/actor.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's buffer grows its arrays, the buffer here preallocates them by this size

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/actor.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/noise.h"

#include <cstdint>
#include <variant>

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

int64_t Actor::action_generators(const Noise &noise) const {
    // 1. the set actor of the options
    const auto *set = std::get_if<SetActor>(&options_.method);
    // 2. no set actor: no generators
    if (!set) {
        return 0;
    }
    // 3. the generators of the output set of one observation over the noise ball
    torch::NoGradGuard no_grad;
    // 4. the first parameter for dtype and device
    const torch::Tensor p = module_->parameters().front();
    // 5. the observation dimension
    const int64_t n = network().input_dim();
    // 6. the zero observation
    const torch::Tensor c = torch::zeros({1, n}, p.options());
    // 7. the generators of the action set
    return evaluate_set(network(), c, noise_generators(noise, n, 1, p.options()), set->propagation)
        .G.size(1);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
