// test_environment_initial_set_torch - the set of the initial states
//
// The interval of a drawn start is a zonotope with the interval's center and half-widths; a fixed
// start is a point without generators.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/reset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/backend/torch.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/environment.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    const CtrlEnvironment env = rl_test::quad_env();
    const Zonotope box = env.initial_set(EnvOptions::Initial::uniform);
    // the interval [-4, 4] x [0, 0]
    check(to_torch(box.center())[0].item<double>() == 0.0 &&
              to_torch(box.generators())[0][0].item<double>() == 4.0,
          "a drawn start is the interval");
    const Zonotope point = env.initial_set(EnvOptions::Initial::inf);
    check(to_torch(point.center())[0].item<double>() == -4.0 &&
              to_torch(point.generators()).size(0) == 0,
          "a fixed start is a point");
    {
        ChecksScope off(false);
        check(to_torch(env.initial_set(EnvOptions::Initial::sup).center())[0].item<double>() == 4.0,
              "the upper corner with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
