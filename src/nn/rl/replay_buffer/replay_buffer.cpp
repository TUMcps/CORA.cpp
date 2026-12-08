// replay_buffer - the constructor of ReplayBuffer
//
// The rows are preallocated on the device: capacity rows of states, actions (and their
// generators for set-based critics), rewards, next states and flags; the generator of the
// samples is a seeded CPU generator of its own, so the buffer never touches torch's global one.
// Raises Error::wrong_value unless the capacity and the sizes of a state and an action are positive
// and the number of generators is not negative.
//
// Syntax:
//           ReplayBuffer buffer(capacity, n, m, gens, options, seed);
//
// Inputs:
//           capacity - the number of transitions kept
//           n - the size of a state
//           m - the size of an action
//           gens - the number of rows of an action's generators (0: points)
//           options - dtype and device
//           seed - the seed of the samples
//
// Outputs:
//           buffer - an empty buffer
//
// See also: cora/nn/rl/replay_buffer.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Manuel Wendl
// CORA: nn/rl/@buffer/buffer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

#include "cora/global/error.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace cora::nn::rl {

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

ReplayBuffer::ReplayBuffer(int64_t capacity, int64_t observation_dim, int64_t action_dim,
                           int64_t gens, const torch::TensorOptions &options, uint64_t seed)
    : capacity_(capacity), generator_(torch::make_generator<torch::CPUGeneratorImpl>(seed)) {
    // 1. fail for an empty buffer
    if (!(capacity > 0 && observation_dim > 0 && action_dim > 0 && gens >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("ReplayBuffer: sizes must be positive"));
    }
    // 2. the states
    state_ = torch::empty(aux_shape(capacity, {observation_dim}), options);
    // 3. the next states
    next_state_ = torch::empty(aux_shape(capacity, {observation_dim}), options);
    // 4. the actions
    action_ = torch::empty(aux_shape(capacity, {action_dim}), options);
    // 5. the action generators, if any
    if (gens > 0) {
        gens_ = torch::empty(aux_shape(capacity, {gens, action_dim}), options);
    }
    // 6. the scalars of a transition
    reward_ = torch::empty({capacity}, options);
    // 7. the terminations
    terminated_ = torch::empty({capacity}, options);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
