// test_actor_act_torch - the actions of an actor at observations
//
// The actions are the network's at the observations, without a graph; observations of another
// size are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: Actor::act has no CORA original (CORA evaluates the network in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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
    Actor actor(rl_test::small_actor(2, 1), ActorOptions{}, rl_test::cpu64());
    torch::manual_seed(4);
    const torch::Tensor x = torch::rand({5, 2}, rl_test::cpu64());
    const torch::Tensor a = actor.act(x);
    const torch::Tensor want = to_torch(actor.network().evaluate(from_torch(x))).detach();
    // the network's actions, without a graph
    check(a.size(0) == 5 && a.size(1) == 1 && !a.requires_grad() && torch::allclose(a, want),
          "the actions are the network's, without a graph");
    check(raises([&] { actor.act(torch::rand({5, 3}, rl_test::cpu64())); },
                 Error::dimension_mismatch),
          "observations of another size are refused");
    {
        ChecksScope off(false);
        check(torch::equal(actor.act(x), a), "the same actions with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
