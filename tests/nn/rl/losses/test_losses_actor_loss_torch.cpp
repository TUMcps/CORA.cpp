// test_losses_actor_loss_torch - the loss of an actor
//
// A point actor's loss is minus the mean value of its actions; a set-based actor adds a size
// term; a set-based critic with a point actor is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@actor/train.m
// CORA: nn/rl/@critic/getPolicyGradient.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/noise.h"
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
    const NeuralNetwork actor = rl_test::small_actor(2, 1), critic = rl_test::small_critic(3);
    torch::manual_seed(4);
    const torch::Tensor s = torch::rand({4, 2}, rl_test::cpu64());
    const RlLoss l = actor_loss(actor, critic, s, Noise{}, PointActor{}, PointCritic{});
    const torch::Tensor a = to_torch(actor.evaluate(from_torch(s)));
    const torch::Tensor q = to_torch(critic.evaluate(from_torch(torch::cat({s, a}, 1))));
    // minus the mean value
    check(std::abs(l.center.item<double>() + q.mean().item<double>()) < 1e-12,
          "minus the mean value");
    const RlLoss set = actor_loss(actor, critic, s, Noise{}, SetActor{}, PointCritic{});
    check(set.vol.item<double>() != 0.0 && std::isfinite(set.total.item<double>()),
          "a set-based actor adds the size of its action set");
    check(raises([&] { actor_loss(actor, critic, s, Noise{}, PointActor{}, SetCritic{}); },
                 Error::wrong_field_value),
          "a set-based critic needs a set-based actor");
    {
        ChecksScope off(false);
        check(std::isfinite(actor_loss(actor, critic, s, Noise{}, PointActor{}, PointCritic{})
                                .total.item<double>()),
              "the loss with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
