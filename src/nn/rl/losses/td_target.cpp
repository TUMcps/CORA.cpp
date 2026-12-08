// td_target - the temporal-difference targets
//
// r + (1 - terminated) gamma q, with the rewards a column.
//
// Syntax:
//           y = td_target(reward, terminated, q, gamma);
//
// Inputs:
//           reward - the rewards (B)
//           terminated - the flags (B)
//           q - the values (B, 1)
//           gamma - the discount
//
// Outputs:
//           y - the targets (B, 1)
//
// See also: soft_update, cora/nn/rl/losses.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA computes the targets in place in trainNetworkStep

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/losses.h"

#include "cora/global/error.h"

#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of td_target are wrong.
void aux_check_inputs(const torch::Tensor &reward, const torch::Tensor &terminated,
                      const torch::Tensor &q) {
    if (!(q.dim() == 2 && q.size(1) == 1 && reward.numel() == q.size(0) &&
          terminated.numel() == q.size(0))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("td_target: the rewards and flags are (B) and the values (B, 1)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor td_target(const torch::Tensor &reward, const torch::Tensor &terminated,
                        const torch::Tensor &q, double gamma) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(reward, terminated, q);
    }

    // 1. r + (1 - done) gamma q, with the rewards a column
    return reward.unsqueeze(1) + (1.0 - terminated.unsqueeze(1)) * gamma * q;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
