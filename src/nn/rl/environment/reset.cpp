// reset - starts new episodes
//
// The initial states of the N environments drawn from the box of the options by the seeded CPU
// generator: uniform, a corner (CORA's 'symmetric', a fair coin per coordinate), the center, or
// the lower or upper corner.
//
// Syntax:
//           obs = env.reset();
//
// Inputs:
//           env - a CtrlEnvironment
//
// Outputs:
//           obs - the observations (N, n)
//
// See also: step, initial_set, cora/nn/rl/environment.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/reset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/environment.h"

#include "cora/global/error.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

torch::Tensor CtrlEnvironment::reset() {
    // check inputs
    InputChecks checks;

    const int64_t N = options_.num_envs, n = plant_.dim();
    const torch::Tensor inf = torch::tensor(options_.x0_inf, tensor_options_),
                        sup = torch::tensor(options_.x0_sup, tensor_options_);
    // the draws come from the seeded CPU generator
    const auto draw = [&] {
        return torch::rand({N, n}, generator_, tensor_options_.device(torch::kCPU))
            .to(tensor_options_.device());
    };
    switch (options_.initial) {
    case EnvOptions::Initial::uniform:
        state_ = inf + (sup - inf) * draw();
        break;
    case EnvOptions::Initial::symmetric:
        // a corner of the box, each coordinate by a fair coin (CORA's binornd)
        state_ = torch::where(draw() < 0.5, inf.expand({N, n}), sup.expand({N, n}));
        break;
    case EnvOptions::Initial::center:
        state_ = (0.5 * (inf + sup)).expand({N, n}).clone();
        break;
    case EnvOptions::Initial::inf:
        state_ = inf.expand({N, n}).clone();
        break;
    case EnvOptions::Initial::sup:
        // every environment starts at the upper corner
        state_ = sup.expand({N, n}).clone();
        break;
    default:
        CORA_FAIL(Error::wrong_value, "CtrlEnvironment::reset: an unknown initial option");
    }
    step_number_ = 1;
    return state_.clone();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
