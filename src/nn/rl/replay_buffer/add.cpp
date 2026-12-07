// add - stores transitions in the next rows of the ring
//
// The rows are written with index_copy_ at the positions of the ring (a device tensor of
// indices); once full the oldest rows are overwritten, and of more rows than the capacity the
// last ones are kept.
//
// Syntax:
//           buffer.add(t);
//
// Inputs:
//           t - a ReplayTransition of N rows
//
// Outputs:
//           buffer - with the rows stored
//
// See also: sample, cora/nn/rl/replay_buffer.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@buffer/fillBuffer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <algorithm>
#include <cstdint>
#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of the transition (the last `kept` of its N) at the positions `at` of the buffers.
void aux_store(const ReplayTransition &t, const torch::Tensor &at, int64_t kept,
               torch::Tensor &state, torch::Tensor &next_state, torch::Tensor &action,
               torch::Tensor &reward, torch::Tensor &terminated, torch::Tensor &gens) {
    const int64_t N = t.state.size(0);
    const auto put = [&](torch::Tensor &to, const torch::Tensor &from) {
        to.index_copy_(0, at, from.slice(0, N - kept, N).to(to.options()));
    };
    put(state, t.state);
    put(next_state, t.next_state);
    put(action, t.action);
    put(reward, t.reward.reshape({N}));
    put(terminated, t.terminated.reshape({N}));
    if (gens.defined()) {
        put(gens, t.action_gens);
    }
}

/// Raises if the rows of a transition differ, or a set-based buffer gets no action generators.
void aux_check_transition(const ReplayTransition &t, const torch::Tensor &gens) {
    const int64_t N = t.state.size(0);
    if (!(t.action.size(0) == N && t.next_state.size(0) == N && t.reward.numel() == N &&
          t.terminated.numel() == N)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("ReplayBuffer::add: the rows of a transition differ"));
    }
    if (!(!gens.defined() || (t.action_gens.defined() && t.action_gens.size(0) == N &&
                              t.action_gens.size(1) == gens.size(1)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("ReplayBuffer::add: the buffer of set-based critics stores "
                              "the generators of the actions"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void ReplayBuffer::add(const ReplayTransition &t) {
    // check inputs
    InputChecks checks;

    // 1. fail if the rows of the transition differ
    aux_check_transition(t, gens_);
    // 2. the rows of the transition
    const int64_t N = t.state.size(0);
    // 3. the rows beyond the capacity keep the last
    const int64_t kept = std::min(N, capacity_);
    // 4. the N rows after the last one, as a ring
    const torch::Tensor at =
        ((position_ + torch::arange(N - kept, N, torch::kLong)) % capacity_).to(state_.device());
    // 5. the rows into the buffers
    aux_store(t, at, kept, state_, next_state_, action_, reward_, terminated_, gens_);
    // 6. the position after them
    position_ = (position_ + N) % capacity_;
    // 7. the size
    size_ = std::min(capacity_, size_ + N);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
