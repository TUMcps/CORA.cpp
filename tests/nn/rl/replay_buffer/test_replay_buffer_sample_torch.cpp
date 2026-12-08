// test_replay_buffer_sample_torch - drawing a batch from the buffer
//
// A sample holds whole stored transitions; the same seed draws the same rows; an empty buffer
// cannot be sampled.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@buffer/getRandomBatch.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <cstdint>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    ReplayBuffer buffer(8, 2, 1, 0, rl_test::cpu64(), 7), twin(8, 2, 1, 0, rl_test::cpu64(), 7);
    check(raises([&] { buffer.sample(2); }, Error::wrong_value),
          "an empty buffer cannot be sampled");
    const ReplayTransition t = rl_test::transitions(6, 2, 1);
    buffer.add(t);
    twin.add(t);
    const Batch b = buffer.sample(10);
    bool whole = true;
    for (int64_t k = 0; k < 10; ++k) {
        // the row of the reward is the row of the state
        const torch::Tensor row = (t.reward == b.reward[k]).nonzero().squeeze(1);
        whole = whole && row.numel() == 1 && torch::equal(t.state[row.item<int64_t>()], b.state[k]);
    }
    check(whole && b.state.size(0) == 10, "a sample holds whole stored transitions");
    check(torch::equal(twin.sample(10).reward, b.reward), "the same seed draws the same rows");
    {
        ChecksScope off(false);
        check(buffer.sample(3).state.size(0) == 3, "a sample with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
