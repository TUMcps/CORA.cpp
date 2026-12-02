// load - reads a buffer that save wrote
//
// The generator, and the rows if there are (into the first rows of the ring); a file with more
// rows than the capacity is refused.
//
// Syntax:
//           buffer.load(archive);
//
// Inputs:
//           archive - a torch input archive of save
//
// Outputs:
//           buffer - as it was saved
//
// See also: save, cora/nn/rl/agent.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA loads an agent with MATLAB's load; the buffer's part of Agent::load

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

#include "cora/global/error.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

void ReplayBuffer::load(torch::serialize::InputArchive &archive) {
    torch::Tensor generator_state;
    c10::IValue count, ring_at;
    archive.read("generator", generator_state);
    archive.read("size", count);
    archive.read("position", ring_at);
    generator_.set_state(generator_state.cpu());
    const int64_t n = count.toInt();
    if (!(n >= 0 && n <= capacity_))
        CORA_FAIL(Error::wrong_value, "ReplayBuffer::load: " + std::to_string(n) +
                                          " rows do not fit a buffer of " +
                                          std::to_string(capacity_));
    reset();
    // the rows into the first n rows of the ring
    const auto get = [&](const char *key, torch::Tensor &to) {
        torch::Tensor from;
        archive.read(key, from);
        torch::NoGradGuard no_grad;
        to.slice(0, 0, n).copy_(from);
    };
    if (n > 0) {
        get("state", state_);
        get("next_state", next_state_);
        get("action", action_);
        get("reward", reward_);
        get("terminated", terminated_);
        if (gens_.defined()) get("gens", gens_);
    }
    size_ = n;
    position_ = ring_at.toInt();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
