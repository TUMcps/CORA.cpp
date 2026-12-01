// priv_buffer - the replay buffer on the device
//
// See cora/nn/rl/replay_buffer.h. The rows are written with index_copy_ at the positions of the
// ring (a device tensor of indices), and read with index_select at drawn indices; the generator
// is a seeded CPU generator of its own, so that the buffer never touches torch's global one.
//
// Syntax:
//           ReplayBuffer buffer(capacity, n, m, gens, options, seed);   buffer.add(t);
//
// See also: cora/nn/rl/replay_buffer.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@buffer/buffer.m
// CORA: nn/rl/@buffer/fillBuffer.m
// CORA: nn/rl/@buffer/getRandomBatch.m
// CORA: nn/rl/@buffer/storeVisualData.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

#include "cora/global/error.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shape (rows, tail...) of a tensor.
std::vector<int64_t> aux_shape(int64_t rows, std::initializer_list<int64_t> tail) {
    std::vector<int64_t> shape{rows};
    shape.insert(shape.end(), tail.begin(), tail.end());
    return shape;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The transitions ---------------------------------------------------------------------------------

ReplayBuffer::ReplayBuffer(int64_t capacity, int64_t observation_dim, int64_t action_dim,
                           int64_t gens, const torch::TensorOptions &options, uint64_t seed)
    : capacity_(capacity), generator_(torch::make_generator<torch::CPUGeneratorImpl>(seed)) {
    if (!(capacity > 0 && observation_dim > 0 && action_dim > 0 && gens >= 0))
        CORA_FAIL(Error::wrong_value, std::string("ReplayBuffer: sizes must be positive"));
    state_ = torch::empty(aux_shape(capacity, {observation_dim}), options);
    next_state_ = torch::empty(aux_shape(capacity, {observation_dim}), options);
    action_ = torch::empty(aux_shape(capacity, {action_dim}), options);
    if (gens > 0) gens_ = torch::empty(aux_shape(capacity, {gens, action_dim}), options);
    // the scalars of a transition
    reward_ = torch::empty({capacity}, options);
    terminated_ = torch::empty({capacity}, options);
}

void ReplayBuffer::add(const ReplayTransition &t) {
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

Batch ReplayBuffer::sample(int64_t batch) {
    if (!(size_ > 0 && batch > 0))
        CORA_FAIL(Error::wrong_value,
                  std::string("ReplayBuffer::sample: ") +
                      (size_ == 0 ? "the buffer is empty" : "the batch size must be positive"));
    // the indices come from a seeded CPU generator, moved to the device
    const torch::Tensor at =
        torch::randint(size_, {batch}, generator_, torch::TensorOptions().dtype(torch::kLong))
            .to(state_.device());
    Batch b{state_.index_select(0, at), action_.index_select(0, at), reward_.index_select(0, at),
            next_state_.index_select(0, at), terminated_.index_select(0, at)};
    if (gens_.defined()) b.action_gens = gens_.index_select(0, at);
    return b;
}

void ReplayBuffer::reset() {
    size_ = position_ = 0;
    visual_episode_.clear();
    visual_data_.clear();
}

// Saving and loading ------------------------------------------------------------------------------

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

// The visual data ---------------------------------------------------------------------------------

void ReplayBuffer::store_visual(const torch::Tensor &trajectory, int64_t episode) {
    // a new episode starts a new entry, the same one continues the last
    if (visual_episode_.empty() || episode > visual_episode_.back()) {
        visual_episode_.push_back(episode);
        visual_data_.push_back(trajectory.detach().clone());
    } else {
        visual_data_.back() = torch::cat({visual_data_.back(), trajectory.detach()}, 0);
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
