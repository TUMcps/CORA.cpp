// replay_buffer - the transitions an agent learns from, on the device, as a ring
//
// add() stores a batch of transitions (state, action, reward, next state, terminated) in the
// next rows of preallocated tensors on the device, overwriting the oldest once full; sample() draws
// rows uniformly (with replacement) by a seeded CPU generator, moved to the device as one index
// tensor, so a seed gives the same batches on every device. For set-based critics a transition has
// the generators of its action set as well (q rows per action): the action zonotope c, G padded to
// the generators of the noise. The visual data (the trajectories of every vis_rate-th episode, for
// plots) are store_visual. Nothing here copies to the host.
//
// Syntax:
//           ReplayBuffer buffer(capacity, obs_dim, act_dim, gens, options, seed);
//           buffer.add(t);
//           Batch b = buffer.sample(64);
//
// Inputs:
//           capacity - the number of transitions kept
//           obs_dim - the dimension of a state
//           act_dim - the dimension of an action
//           gens - the number of rows of an action's generators (0: points)
//           options - dtype and device of the tensors
//           seed - the seed of the sampling
//           t - a ReplayTransition of N rows
//
// Outputs:
//           b.state - the states (B, n)
//           b.action - the actions (B, m)
//           b.action_gens - the generators of the action sets (B, q, m), if gens > 0
//           b.reward - the rewards (B)
//           b.next_state - the next states (B, n)
//           b.terminated - whether the episode ended (B, 0 or 1)
//
// See also: cora/nn/rl/agent.h, docs/nn_rl.md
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

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace cora::nn::rl {

/// N transitions: rows of states, actions, rewards, next states and terminal flags (0 or 1); the
/// generators of the action sets (N, q, m) of a set-based critic (else undefined).
struct ReplayTransition {
    /// The states.
    torch::Tensor state;
    /// The actions.
    torch::Tensor action;
    /// The rewards.
    torch::Tensor reward;
    /// The next states.
    torch::Tensor next_state;
    /// Whether the next state is terminal.
    torch::Tensor terminated;

    /// The generators of the actions of a set-based agent.
    torch::Tensor action_gens = torch::Tensor();
};

/// A batch of transitions.
using Batch = ReplayTransition;

/// The transitions an agent learns from, on the device, as a ring.
class ReplayBuffer {
  public:
    /// The buffer of a capacity, observation and action dimensions and generators.
    ReplayBuffer(int64_t capacity, int64_t observation_dim, int64_t action_dim, int64_t gens,
                 const torch::TensorOptions &options, uint64_t seed);
    /// Stores the rows of t after the last stored one (the oldest rows are overwritten when full).
    void add(const ReplayTransition &t);
    /// `batch` rows drawn uniformly with replacement; an error while the buffer is empty.
    Batch sample(int64_t batch);
    /// Empties the buffer.
    void reset();

    /// The number of transitions in the buffer.
    int64_t size() const { return size_; }

    /// The capacity of the buffer.
    int64_t capacity() const { return capacity_; }
    /// Where the next transition goes (0-based).
    int64_t position() const { return position_; }

    /// Records a trajectory of an episode for plots: the rows of one episode are appended.
    void store_visual(const torch::Tensor &trajectory, int64_t episode);

    /// The episodes of the visual data.
    const std::vector<int64_t> &visual_episodes() const { return visual_episode_; }

    /// The visual data of the episodes.
    const std::vector<torch::Tensor> &visual_data() const { return visual_data_; }

    /// Writes the state of the generator and, with `contents`, the stored rows (an agent's save).
    void save(torch::serialize::OutputArchive &archive, bool contents) const;
    /// Reads what save wrote: the generator, and the rows if there are (else empty).
    void load(torch::serialize::InputArchive &archive);

  private:
    int64_t capacity_, size_ = 0, position_ = 0;
    torch::Tensor state_, action_, gens_, reward_, next_state_, terminated_;
    torch::Generator generator_;
    std::vector<int64_t> visual_episode_;
    std::vector<torch::Tensor> visual_data_;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
