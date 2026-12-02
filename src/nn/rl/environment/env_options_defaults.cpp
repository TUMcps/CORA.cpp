// env_options_defaults - the default reach options of the set-valued steps
//
// CORA's set-valued reach of a control step: alg 'lin', tensorOrder 3, taylorTerms 4,
// zonotopeOrder 200.
//
// Syntax:
//           env_options_defaults() - EnvOptions::defaults, e.g.
//           alg::Linearization alg = EnvOptions::defaults();
//
// Inputs:
//           (none)
//
// Outputs:
//           alg - the options of the reach
//
// See also: env_options_validate, cora/nn/rl/environment.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA.cpp only: typed options; CORA sets the reach options in its constructor

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/environment.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

alg::Linearization EnvOptions::defaults() {
    alg::Linearization alg;
    alg.time_step = 0.01;
    alg.taylor_terms = 4;
    alg.zonotope_order = 200;
    alg.tensor_order = 3;
    alg.error_order = 10;
    alg.intermediate_order = 50;
    return alg;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
