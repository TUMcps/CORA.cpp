// test_losses_critic_loss_torch - the loss of a critic
//
// A point critic's loss is half the mean squared error against the targets, with a zero size
// term; a set-based critic without the generators of the actions is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@critic/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/noise.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdlib>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    const NeuralNetwork critic = rl_test::small_critic(3);
    const Batch b = rl_test::transitions(4, 2, 1);
    const torch::Tensor target = torch::ones({4, 1}, rl_test::cpu64());
    const RlLoss l = critic_loss(critic, b, target, Noise{}, PointCritic{});
    const torch::Tensor q =
        to_torch(critic.evaluate(from_torch(torch::cat({b.state, b.action}, 1))));
    // half the mean squared error
    check(std::abs(l.center.item<double>() - 0.5 * (target - q).square().mean().item<double>()) <
                  1e-12 &&
              l.vol.item<double>() == 0.0,
          "half the mean squared error");
    check(raises([&] { critic_loss(critic, b, target, Noise{}, SetCritic{}); }, Error::wrong_value),
          "a set-based critic needs the generators of the actions");
    {
        ChecksScope off(false);
        check(std::isfinite(
                  critic_loss(critic, b, target, Noise{}, PointCritic{}).total.item<double>()),
              "the loss with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
