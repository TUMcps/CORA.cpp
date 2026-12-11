// test_actor_train_torch - one training step of an actor
//
// A step changes the actor's parameters and leaves the critic's alone (only the actor is
// differentiated); a point actor against a set-based critic is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@actor/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/actor.h"
#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/noise.h"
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
    Actor actor(rl_test::small_actor(2, 1), ActorOptions{}, rl_test::cpu64());
    Critic critic(rl_test::small_critic(3), CriticOptions{}, rl_test::cpu64());
    torch::manual_seed(4);
    const torch::Tensor state = torch::rand({8, 2}, rl_test::cpu64());
    const torch::Tensor w_actor = actor.module()->parameters().front().detach().clone();
    const torch::Tensor w_critic = critic.module()->parameters().front().detach().clone();
    const RlLoss loss = actor.train(critic, state, Noise{});
    // the actor moves, the critic stays
    check(!torch::equal(actor.module()->parameters().front(), w_actor) &&
              torch::equal(critic.module()->parameters().front(), w_critic) &&
              std::isfinite(loss.total.item<double>()),
          "a step moves the actor and not the critic");
    CriticOptions set_critic;
    set_critic.method = SetCritic{};
    Critic set(rl_test::small_critic(3), set_critic, rl_test::cpu64());
    check(raises([&] { actor.train(set, state, Noise{}); }, Error::wrong_field_value),
          "a point actor against a set-based critic is refused");
    {
        ChecksScope off(false);
        check(std::isfinite(actor.train(critic, state, Noise{}).total.item<double>()),
              "a step with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
