// store_visual - records a trajectory for plots
//
// A new episode starts a new entry of the visual data, the rows of the same episode are appended
// to the last one. The data is detached from the graph.
//
// Syntax:
//           buffer.store_visual(trajectory, episode);
//
// Inputs:
//           trajectory - states of the episode (T, n)
//           episode - its number
//
// Outputs:
//           buffer - with the trajectory recorded
//
// See also: cora/nn/rl/replay_buffer.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@buffer/storeVisualData.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ReplayBuffer::store_visual are wrong.
void aux_check_inputs(const torch::Tensor &trajectory) {
    if (!(trajectory.dim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("ReplayBuffer::store_visual: a trajectory is (T, n)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void ReplayBuffer::store_visual(const torch::Tensor &trajectory, int64_t episode) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectory);
    }

    // 1. a new episode starts a new entry, the same one continues the last
    if (visual_episode_.empty() || episode > visual_episode_.back()) {
        visual_episode_.push_back(episode);
        visual_data_.push_back(trajectory.detach().clone());
    } else {
        visual_data_.back() = torch::cat({visual_data_.back(), trajectory.detach()}, 0);
    }
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
