// test_critic_train_torch - one training step of a critic
//
// A step on a batch lowers the critic's loss against fixed targets; a set-based critic without
// the generators of the actions is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@critic/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/noise.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <cmath>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    Critic critic(rl_test::small_critic(3), CriticOptions{}, rl_test::cpu64());
    const Batch batch = rl_test::transitions(16, 2, 1);
    const torch::Tensor target = torch::ones({16, 1}, rl_test::cpu64());
    const double first = critic.train(batch, target, Noise{}).center.item<double>();
    double last = first;
    for (int k = 0; k < 50; ++k) {
        last = critic.train(batch, target, Noise{}).center.item<double>();
    }
    // steps towards fixed targets lower the loss
    check(last < first, "steps lower the loss against fixed targets");
    CriticOptions set_options;
    set_options.method = SetCritic{};
    Critic set(rl_test::small_critic(3), set_options, rl_test::cpu64());
    check(raises([&] { set.train(batch, target, Noise{}); }, Error::wrong_value),
          "a set-based critic needs the generators of the actions");
    {
        ChecksScope off(false);
        check(std::isfinite(critic.train(batch, target, Noise{}).total.item<double>()),
              "a step with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
