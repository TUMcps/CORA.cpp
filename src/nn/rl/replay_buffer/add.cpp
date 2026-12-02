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
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@buffer/fillBuffer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

#include "cora/global/error.h"
#include "cora/global/settings.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

void ReplayBuffer::add(const ReplayTransition &t) {
    // check inputs
    InputChecks checks;

    const int64_t N = t.state.size(0);
    if (!(t.action.size(0) == N && t.next_state.size(0) == N && t.reward.numel() == N &&
          t.terminated.numel() == N))
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("ReplayBuffer::add: the rows of a transition differ"));
    if (!(!gens_.defined() || (t.action_gens.defined() && t.action_gens.size(0) == N &&
                               t.action_gens.size(1) == gens_.size(1))))
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("ReplayBuffer::add: the buffer of set-based critics stores "
                              "the generators of the actions"));
    // N rows after the last one, as a ring (the rows beyond the capacity keep the last)
    const int64_t kept = std::min(N, capacity_);
    const torch::Tensor at =
        ((position_ + torch::arange(N - kept, N, torch::kLong)) % capacity_).to(state_.device());
    const auto put = [&](torch::Tensor &to, const torch::Tensor &from) {
        to.index_copy_(0, at, from.slice(0, N - kept, N).to(to.options()));
    };
    put(state_, t.state);
    put(next_state_, t.next_state);
    put(action_, t.action);
    put(reward_, t.reward.reshape({N}));
    put(terminated_, t.terminated.reshape({N}));
    if (gens_.defined()) put(gens_, t.action_gens);
    position_ = (position_ + N) % capacity_;
    size_ = std::min(capacity_, size_ + N);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
