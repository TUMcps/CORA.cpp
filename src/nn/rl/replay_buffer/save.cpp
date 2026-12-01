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
// Last update:   01-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA saves an agent with MATLAB's save; the buffer's part of Agent::save

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

void ReplayBuffer::save(torch::serialize::OutputArchive &archive, bool contents) const {
    archive.write("generator", generator_.get_state());
    archive.write("size", c10::IValue(contents ? size_ : int64_t(0)));
    archive.write("position", c10::IValue(contents ? position_ : int64_t(0)));
    if (!contents) return;
    // the stored rows: the first size rows of the ring
    archive.write("state", state_.slice(0, 0, size_));
    archive.write("next_state", next_state_.slice(0, 0, size_));
    archive.write("action", action_.slice(0, 0, size_));
    archive.write("reward", reward_.slice(0, 0, size_));
    archive.write("terminated", terminated_.slice(0, 0, size_));
    if (gens_.defined()) archive.write("gens", gens_.slice(0, 0, size_));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
