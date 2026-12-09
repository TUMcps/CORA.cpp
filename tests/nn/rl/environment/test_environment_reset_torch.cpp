// test_environment_reset_torch - the start of the episodes
//
// The initial states are the interval's center, lower or upper corner as the options say, drawn
// states lie in the interval, the step number is 1; an unknown way to start is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/reset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/environment.h"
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
    CtrlEnvironment env = rl_test::quad_env();
    env.set_initial(EnvOptions::Initial::center);
    const torch::Tensor x = env.reset();
    check(x.size(0) == 1 && x[0][0].item<double>() == 0.0 && env.step_number() == 1,
          "the center of the interval");
    // a drawn state lies in the interval
    env.set_initial(EnvOptions::Initial::uniform);
    const double x1 = env.reset()[0][0].item<double>();
    check(x1 >= -4.0 && x1 <= 4.0, "a drawn state lies in the interval");
    env.set_initial(static_cast<EnvOptions::Initial>(9));
    check(raises([&] { env.reset(); }, Error::wrong_value), "an unknown way to start");
    {
        ChecksScope off(false);
        env.set_initial(EnvOptions::Initial::sup);
        check(env.reset()[0][0].item<double>() == 4.0, "the upper corner with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
