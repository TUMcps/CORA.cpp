// test_environment_step_torch - one control step of an environment
//
// A step from the upper corner moves the state by the flow and gives a reward; a step before a
// reset and an action of another size are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/step.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/environment.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <cstdlib>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    CtrlEnvironment env = rl_test::quad_env();
    const torch::Tensor u = torch::zeros({1, 1}, rl_test::cpu64());
    check(raises([&] { env.step(u); }, Error::wrong_value), "a step before a reset");
    env.set_initial(EnvOptions::Initial::sup);
    env.reset();
    const StepResult r = env.step(u);
    // x2' = 1 / (2 m) - g with u = 0
    const double v = (1.0 / 0.1 - 9.81) * 0.1;
    check(std::abs(r.observation[0][1].item<double>() - v) < 1e-9 && env.step_number() == 2 &&
              r.reward.size(0) == 1 && !r.terminated[0].item<bool>(),
          "a step follows the flow");
    check(raises([&] { env.step(torch::zeros({1, 2}, rl_test::cpu64())); },
                 Error::dimension_mismatch),
          "an action of another size");
    {
        ChecksScope off(false);
        check(env.step(u).observation.size(1) == 2, "a step with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
