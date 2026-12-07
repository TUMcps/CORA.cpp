// test_replay_buffer_add_torch - storing transitions in the ring
//
// Rows fill the next positions; once full the oldest are overwritten and the size stays at the
// capacity; a transition whose parts have different rows is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@buffer/fillBuffer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    ReplayBuffer buffer(5, 2, 1, 0, rl_test::cpu64(), 7);
    buffer.add(rl_test::transitions(3, 2, 1));
    check(buffer.size() == 3 && buffer.position() == 3, "three rows fill three positions");
    // the ring wraps at the capacity
    buffer.add(rl_test::transitions(4, 2, 1));
    check(buffer.size() == 5 && buffer.position() == 2, "the ring wraps at the capacity");
    ReplayTransition wrong = rl_test::transitions(3, 2, 1);
    wrong.reward = torch::zeros({2}, rl_test::cpu64());
    check(raises([&] { buffer.add(wrong); }, Error::dimension_mismatch),
          "parts of different rows are refused");
    {
        ChecksScope off(false);
        buffer.add(rl_test::transitions(1, 2, 1));
        check(buffer.size() == 5 && buffer.position() == 3, "a row with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
