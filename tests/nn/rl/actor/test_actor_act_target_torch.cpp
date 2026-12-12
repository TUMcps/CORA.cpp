// test_actor_act_target_torch - the actions of an actor's target network
//
// A new actor's target is a copy of its network, so it acts the same; after a soft update
// towards changed weights it acts otherwise; observations of another size are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: Actor::act_target has no CORA original (CORA evaluates the target in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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
    // the target starts as a copy of the network
    check(torch::equal(actor.act_target(x), actor.act(x)), "the target starts as the network");
    {
        torch::NoGradGuard no_grad;
        for (torch::Tensor &p : actor.module()->parameters()) {
            p.add_(0.5);
        }
    }
    actor.update_target(1.0);
    check(torch::allclose(actor.act_target(x), actor.act(x)),
          "after a full soft update the target acts as the changed network");
    check(raises([&] { actor.act_target(torch::rand({5, 1}, rl_test::cpu64())); },
                 Error::dimension_mismatch),
          "observations of another size are refused");
    {
        ChecksScope off(false);
        check(actor.act_target(x).size(0) == 5, "a call with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
