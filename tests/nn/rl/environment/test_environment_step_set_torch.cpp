// test_environment_step_set_torch - one set-valued control step
//
// From the point of the upper corner with a point action the next set is two-dimensional, holds
// the state of the point step, and the episode goes on; an environment without the functions
// of the set-valued steps is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/step.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/environment.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <cmath>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    CtrlEnvironment env = rl_test::quad_env();
    const Zonotope x0 = env.initial_set(EnvOptions::Initial::sup);
    const Zonotope u(from_torch(torch::zeros({1}, rl_test::cpu64())),
                     from_torch(torch::full({1, 1}, 0.01, rl_test::cpu64())));
    const SetStep s = env.step_set(x0, u, 1);
    env.set_initial(EnvOptions::Initial::sup);
    env.reset();
    const torch::Tensor x1 = env.step(torch::zeros({1, 1}, rl_test::cpu64())).observation[0];
    // the set holds the point step's state
    const torch::Tensor c = to_torch(s.state.center()), G = to_torch(s.state.generators());
    const torch::Tensor radius = G.abs().sum(0) + 1e-6;
    check(c.size(0) == 2 && !s.done && !s.failed && std::isfinite(s.reward) &&
              ((x1 - c).abs() <= radius).all().item<bool>(),
          "the next set holds the point step's state");
    const CtrlEnvironment bare = rl_test::quad_env(false);
    check(raises([&] { bare.step_set(x0, u, 1); }, Error::wrong_value),
          "the functions of the set-valued steps are needed");
    {
        ChecksScope off(false);
        check(env.step_set(x0, u, 3).done, "the last step ends the episode, with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
