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
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA loads an agent with MATLAB's load; the buffer's part of Agent::load

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

#include "cora/global/error.h"

#include <cstdint>
#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the n rows do not fit a buffer of the capacity.
void aux_check_rows(int64_t n, int64_t capacity) {
    if (!(n >= 0 && n <= capacity)) {
        CORA_FAIL(Error::wrong_value, "ReplayBuffer::load: " + std::to_string(n) +
                                          " rows do not fit a buffer of " +
                                          std::to_string(capacity));
    }
}

/// The rows of the archive's entry into the first n rows of the ring.
void aux_load_rows(torch::serialize::InputArchive &archive, const char *key, torch::Tensor &to,
                   int64_t n) {
    torch::Tensor from;
    archive.read(key, from);
    torch::NoGradGuard no_grad;
    to.slice(0, 0, n).copy_(from);
}

/// What the archive says of the ring: the generator's state, the number of rows, the position.
struct Header {
    torch::Tensor generator;
    int64_t size = 0, position = 0;
};

/// The header of the archive.
Header aux_read_header(torch::serialize::InputArchive &archive) {
    Header h;
    c10::IValue count, ring_at;
    archive.read("generator", h.generator);
    archive.read("size", count);
    archive.read("position", ring_at);
    h.size = count.toInt();
    h.position = ring_at.toInt();
    return h;
}

/// The n rows of every buffer from the archive (the generators if the buffer has them).
void aux_load_all_rows(torch::serialize::InputArchive &archive, int64_t n, torch::Tensor &state,
                       torch::Tensor &next_state, torch::Tensor &action, torch::Tensor &reward,
                       torch::Tensor &terminated, torch::Tensor &gens) {
    if (n <= 0) {
        return;
    }
    aux_load_rows(archive, "state", state, n);
    aux_load_rows(archive, "next_state", next_state, n);
    aux_load_rows(archive, "action", action, n);
    aux_load_rows(archive, "reward", reward, n);
    aux_load_rows(archive, "terminated", terminated, n);
    if (gens.defined()) {
        aux_load_rows(archive, "gens", gens, n);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void ReplayBuffer::load(torch::serialize::InputArchive &archive) {
    // 1. the header of the saved ring
    const Header h = aux_read_header(archive);
    // 2. the generator as saved
    generator_.set_state(h.generator.cpu());
    // 3. the rows fit the buffer
    aux_check_rows(h.size, capacity_);
    // 4. the buffer starts empty
    reset();
    // 5. the rows into the first rows of the ring
    aux_load_all_rows(archive, h.size, state_, next_state_, action_, reward_, terminated_, gens_);
    // 6. the size
    size_ = h.size;
    // 7. the position
    position_ = h.position;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
