// test_actor_bounded_torch - whether an actor's actions are bounded
//
// An actor whose last layer has an activation (tanh) is bounded, one with the identity is not.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: Actor::bounded has no CORA original (CORA reads the last layer in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/rl/actor.h"
#include "cora/nn/rl/options/actor_options.h"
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
    Actor tanh_actor(rl_test::small_actor(2, 1), ActorOptions{}, rl_test::cpu64());
    const NeuralNetwork linear = rl_test::random_network(
        {2, 4, 1}, {Activation::relu, Activation::identity}, 2, rl_test::cpu64());
    Actor linear_actor(linear, ActorOptions{}, rl_test::cpu64());
    // the activation of the last layer decides
    check(tanh_actor.bounded() && !linear_actor.bounded(), "tanh bounds the actions, identity not");
    {
        ChecksScope off(false);
        check(tanh_actor.bounded(), "the same with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
