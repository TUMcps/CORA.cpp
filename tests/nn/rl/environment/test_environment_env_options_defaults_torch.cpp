// test_environment_env_options_defaults_torch - the default reach of an environment
//
// The reach options of the set-valued steps are CORA's: tensor order 3, 4 Taylor terms, zonotope
// order 200, the time step 0.01.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the typed options of the environment; CORA sets them in its constructor

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/environment.h"
#include "testing.h"

using namespace cora;
using namespace cora::dynamics;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    const alg::Linearization alg = EnvOptions::defaults();
    // CORA's options of the set-valued step
    check(alg.tensor_order == 3 && alg.taylor_terms == 4 && alg.zonotope_order == 200 &&
              alg.time_step == 0.01,
          "the reach options are CORA's");
    check(EnvOptions{}.reach.zonotope_order == 200, "an environment's options start from them");
    {
        ChecksScope off(false);
        check(EnvOptions::defaults().error_order == 10, "the same with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
