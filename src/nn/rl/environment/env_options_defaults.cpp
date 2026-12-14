// env_options_defaults - the default options of the set-valued steps of a control environment
//
// The linearization algorithm with time step 0.01, 4 Taylor terms, zonotope order 200, tensor order
// 3, error order 10 and intermediate order 50.
//
// Syntax:
//           env_options_defaults() - EnvOptions::defaults, e.g.
//           alg = EnvOptions::defaults();
//
// Inputs:
//           -
//
// Outputs:
//           alg - the options of the reach, the linearization algorithm
//
// See also: env_options_validate, cora/nn/rl/environment.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: typed options; CORA sets the reach options in its constructor

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/nn/rl/environment.h"

using namespace cora::dynamics;

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

alg::Linearization EnvOptions::defaults() {
    // 1. the linearization algorithm
    alg::Linearization alg;
    // 2. its time step
    alg.time_step = 0.01;
    // 3. its Taylor terms
    alg.taylor_terms = 4;
    // 4. its zonotope order
    alg.zonotope_order = 200;
    // 5. its tensor order
    alg.tensor_order = 3;
    // 6. its error order
    alg.error_order = 10;
    // 7. its intermediate order
    alg.intermediate_order = 50;
    // 8. the algorithm
    return alg;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
