// sample - a batch of transitions drawn from the buffer
//
// Rows drawn uniformly with replacement by the seeded CPU generator and read with index_select
// at the drawn indices, moved to the device as one index tensor.
//
// Syntax:
//           Batch b = buffer.sample(batch);
//
// Inputs:
//           batch - the rows to draw
//
// Outputs:
//           b - the transitions (B rows each)
//
// See also: add, cora/nn/rl/replay_buffer.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@buffer/getRandomBatch.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

Batch ReplayBuffer::sample(int64_t batch) {
    // check inputs
    InputChecks checks;

    // 1. fail if there is nothing to sample
    if (!(size_ > 0 && batch > 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("ReplayBuffer::sample: ") +
                      (size_ == 0 ? "the buffer is empty" : "the batch size must be positive"));
    }
    // 2. the indices come from a seeded CPU generator, moved to the device
    const torch::Tensor at =
        torch::randint(size_, {batch}, generator_, torch::TensorOptions().dtype(torch::kLong))
            .to(state_.device());
    // 3. the batch at the drawn indices
    Batch b{state_.index_select(0, at), action_.index_select(0, at), reward_.index_select(0, at),
            next_state_.index_select(0, at), terminated_.index_select(0, at)};
    // 4. its action generators
    if (gens_.defined()) {
        b.action_gens = gens_.index_select(0, at);
    }
    // 5. the batch
    return b;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
