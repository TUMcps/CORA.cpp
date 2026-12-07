// save - writes the buffer into an archive of an agent
//
// The state of the generator, and with `contents` the stored rows (the first size rows of the
// ring); without them a loaded buffer is empty.
//
// Syntax:
//           buffer.save(archive, contents);
//
// Inputs:
//           archive - a torch output archive
//           contents - whether the rows are written
//
// Outputs:
//           archive - with the buffer
//
// See also: load, cora/nn/rl/agent.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA saves an agent with MATLAB's save; the buffer's part of Agent::save

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

#include <cstdint>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The stored rows: the first size rows of the ring of every buffer.
void aux_save_rows(torch::serialize::OutputArchive &archive, int64_t size,
                   const torch::Tensor &state, const torch::Tensor &next_state,
                   const torch::Tensor &action, const torch::Tensor &reward,
                   const torch::Tensor &terminated, const torch::Tensor &gens) {
    archive.write("state", state.slice(0, 0, size));
    archive.write("next_state", next_state.slice(0, 0, size));
    archive.write("action", action.slice(0, 0, size));
    archive.write("reward", reward.slice(0, 0, size));
    archive.write("terminated", terminated.slice(0, 0, size));
    if (gens.defined()) {
        archive.write("gens", gens.slice(0, 0, size));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void ReplayBuffer::save(torch::serialize::OutputArchive &archive, bool contents) const {
    // 1. the generator
    archive.write("generator", generator_.get_state());
    // 2. the number of rows
    archive.write("size", c10::IValue(contents ? size_ : int64_t(0)));
    // 3. the position
    archive.write("position", c10::IValue(contents ? position_ : int64_t(0)));
    // 4. without contents, no rows
    if (!contents) {
        return;
    }
    // 5. the stored rows
    aux_save_rows(archive, size_, state_, next_state_, action_, reward_, terminated_, gens_);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
