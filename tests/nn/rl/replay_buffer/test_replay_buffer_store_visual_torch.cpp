// test_replay_buffer_store_visual_torch - the trajectories kept for plots
//
// The rows of one episode are appended to its entry, a new episode starts a new one; a
// trajectory that is no matrix is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@buffer/storeVisualData.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    ReplayBuffer buffer(8, 2, 1, 0, rl_test::cpu64(), 7);
    buffer.store_visual(torch::zeros({2, 2}, rl_test::cpu64()), 1);
    buffer.store_visual(torch::ones({3, 2}, rl_test::cpu64()), 1);
    buffer.store_visual(torch::ones({1, 2}, rl_test::cpu64()), 4);
    // one entry per episode
    check(buffer.visual_episodes() == std::vector<int64_t>({1, 4}) &&
              buffer.visual_data()[0].size(0) == 5 && buffer.visual_data()[1].size(0) == 1,
          "the rows of an episode are appended, a new episode starts an entry");
    check(raises([&] { buffer.store_visual(torch::zeros({2}, rl_test::cpu64()), 5); },
                 Error::dimension_mismatch),
          "a trajectory is a matrix");
    {
        ChecksScope off(false);
        buffer.store_visual(torch::ones({1, 2}, rl_test::cpu64()), 6);
        check(buffer.visual_episodes().size() == 3, "a trajectory with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
