// test_rl_buffer_torch - the replay buffer: a ring on the device, seeded sampling, visual data
//
// full the oldest rows are overwritten and the size stays at the capacity; a sample holds only rows
// that are in the buffer, whole (the state, action, reward, next state and flag of one transition
// together); the same seed gives the same samples, another seed other ones, and torch's global
// generator is not used; the generators of set-based actions are stored and sampled with their row;
// an empty buffer cannot be sampled; the trajectories of the same episode are appended.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// PROPERTY: rows added come back unchanged, in the order and at the positions of the ring; once
// PROPERTY: nn/rl/@buffer/getRandomBatch.m
// CORA: nn/rl/@buffer/buffer.m
// CORA: nn/rl/@buffer/fillBuffer.m
// CORA: nn/rl/@buffer/getRandomBatch.m
// CORA: nn/rl/@buffer/storeVisualData.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/replay_buffer.h"
#include "rl_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// N transitions whose rows say which they are: state (i, i), action (-i), reward i, flag i mod 2.
ReplayTransition aux_rows(int64_t first, int64_t N, const torch::TensorOptions &options,
                          int64_t gens) {
    const torch::Tensor i = torch::arange(first, first + N, options);
    ReplayTransition t{torch::stack({i, i}, 1), -i.unsqueeze(1), i,
                       torch::stack({i + 0.5, i + 0.5}, 1), torch::remainder(i, 2.0)};
    if (gens > 0) {
        t.action_gens = (i.view({N, 1, 1}) * torch::ones({N, gens, 1}, options));
    }
    return t;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    for (const std::string &device : rl_test::devices()) {
        const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        ReplayBuffer buffer(10, 2, 1, 0, options, 7);
        check(buffer.size() == 0 && buffer.capacity() == 10, "the buffer starts empty");
        check(test::raises([&] { buffer.sample(2); }, Error::wrong_value),
              "an empty buffer cannot be sampled");
        buffer.add(aux_rows(0, 4, options, 0));
        check(buffer.size() == 4 && buffer.position() == 4, "four rows fill four positions");
        // a sample holds whole rows of the buffer
        bool whole = true;
        const Batch b = buffer.sample(32);
        for (int64_t k = 0; k < 32; ++k) {
            const double i = b.reward[k].item<double>();
            whole = whole && i >= 0 && i < 4 && b.state[k][0].item<double>() == i &&
                    b.action[k][0].item<double>() == -i &&
                    b.next_state[k][1].item<double>() == i + 0.5 &&
                    b.terminated[k].item<double>() == std::fmod(i, 2.0);
        }
        check(whole, "a sample holds whole transitions of the buffer on " + device);
        check(b.state.device().str().substr(0, 3) == device.substr(0, 3),
              "a sample is on the device");
        // the ring: 8 more rows overwrite the oldest two
        buffer.add(aux_rows(4, 8, options, 0));
        check(buffer.size() == 10 && buffer.position() == 2, "the ring wraps at the capacity");
        const Batch all = buffer.sample(400);
        double lowest = 1e9;
        for (int64_t k = 0; k < 400; ++k) {
            lowest = std::min(lowest, all.reward[k].item<double>());
        }
        check(lowest >= 2.0, "the oldest rows were overwritten");
        // a seed fixes the samples, torch's generator is not used
        torch::manual_seed(1);
        const torch::Tensor before = torch::rand({3});
        ReplayBuffer a(10, 2, 1, 0, options, 3), c(10, 2, 1, 0, options, 3),
            d(10, 2, 1, 0, options, 4);
        for (ReplayBuffer *x : {&a, &c, &d}) {
            x->add(aux_rows(0, 10, options, 0));
        }
        torch::manual_seed(1);
        const Batch sa = a.sample(16), sc = c.sample(16), sd = d.sample(16);
        check(torch::equal(sa.reward, sc.reward) && !torch::equal(sa.reward, sd.reward),
              "a seed fixes the samples");
        check(torch::equal(torch::rand({3}), before),
              "sampling leaves torch's global generator alone");
        // a transition larger than the buffer keeps the last rows
        ReplayBuffer small(3, 2, 1, 0, options, 1);
        small.add(aux_rows(0, 5, options, 0));
        const Batch kept = small.sample(60);
        check(kept.reward.min().item<double>() >= 2.0 && small.size() == 3,
              "more rows than the capacity keep the last");
        // the generators of set-based actions go with their rows
        ReplayBuffer sets(10, 2, 1, 3, options, 1);
        sets.add(aux_rows(1, 5, options, 3));
        const Batch gs = sets.sample(20);
        check(gs.action_gens.size(1) == 3 &&
                  (gs.action_gens[0][0][0].item<double>() == gs.reward[0].item<double>()),
              "the generators of an action are stored with its row");
        check(
            test::raises([&] { sets.add(aux_rows(1, 2, options, 0)); }, Error::dimension_mismatch),
            "a set-based buffer refuses transitions without the generators");
        {
            // a valid call without the checks
            ChecksScope off(false);
            sets.add(aux_rows(1, 2, options, 3));
            check(sets.size() == 7, "the buffer adds without the checks");
        }
        // reset and the visual data
        sets.reset();
        check(sets.size() == 0 && sets.position() == 0, "reset empties the buffer");
        sets.store_visual(torch::zeros({2, 2}, options), 1);
        sets.store_visual(torch::ones({3, 2}, options), 1);
        sets.store_visual(torch::ones({1, 2}, options), 5);
        check(sets.visual_episodes() == std::vector<int64_t>({1, 5}) &&
                  sets.visual_data()[0].size(0) == 5,
              "the trajectories of an episode are appended, a new episode starts a new entry");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
