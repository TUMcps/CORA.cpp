// next_exploration - the next exploration noise
//
// Gaussian noise of the exploration scale, or the Ornstein-Uhlenbeck process (theta 0.15, step
// 0.01) advanced one step from the previous noise: e = p - theta p dt + scale sqrt(dt) w for a
// standard normal w. The normal values come from the agent's seeded generator.
//
// Syntax:
//           e = agent.next_exploration(previous);
//
// Inputs:
//           previous - the noise of the last step (N, m)
//
// Outputs:
//           e - the noise of this step (N, m)
//
// See also: explore, train, cora/nn/rl/agent.h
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
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/options/exploration.h"
#include "nn/rl/agent/private/priv_randn.h"

#include "cora/global/error.h"

#include <cmath>
#include <cstdint>
#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Agent::next_exploration are wrong.
void aux_check_inputs(const torch::Tensor &previous, int64_t m) {
    if (!(previous.dim() == 2 && previous.size(1) == m)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("Agent::next_exploration: the previous noise is (N, m)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor Agent::next_exploration(const torch::Tensor &previous) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(previous, actor_->network().output_dim());
    }

    // 1. the exploration options
    const Exploration &e = options_.exploration;
    // 2. a fresh normal draw
    const torch::Tensor w = priv_randn(previous.sizes(), generator_, tensor_options_);
    // 3. the next exploration noise by type
    if (e.type == Exploration::Type::gaussian) {
        return w * e.scale;
    }
    // 4. the Ornstein-Uhlenbeck: theta 0.15, step 0.01
    return previous - 0.15 * previous * 0.01 + e.scale * std::sqrt(0.01) * w;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
