// test_actor_action_generators_torch - the generators of the action sets of an actor
//
// A set-based actor's action set has as many generators as evaluate_set gives for one
// observation over the noise ball (the noise's and the errors'); a point actor has none; a
// noise of generators of another size is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: Actor::action_generators has no CORA original (CORA's buffer grows instead)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/actor.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/noise.h"
#include "cora/nn/rl/options/set_propagation.h"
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
    ActorOptions set;
    set.method = SetActor{};
    Actor actor(rl_test::small_actor(2, 1), set, rl_test::cpu64());
    Noise noise;
    noise.radius = 0.05;
    const SetValue Y =
        evaluate_set(actor.network(), torch::zeros({1, 2}, rl_test::cpu64()),
                     noise_generators(noise, 2, 1, rl_test::cpu64()), SetPropagation{});
    // the generators of one observation's action set
    check(actor.action_generators(noise) == Y.G.size(1) && Y.G.size(1) >= 2,
          "the generators of the action set of one observation");
    Actor point(rl_test::small_actor(2, 1), ActorOptions{}, rl_test::cpu64());
    check(point.action_generators(noise) == 0, "a point actor has no action set");
    Noise wrong;
    wrong.generators = from_torch(torch::eye(3, rl_test::cpu64()));
    check(raises([&] { actor.action_generators(wrong); }, Error::dimension_mismatch),
          "generators of the noise of another size are refused");
    {
        ChecksScope off(false);
        check(actor.action_generators(noise) == Y.G.size(1), "the same with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
