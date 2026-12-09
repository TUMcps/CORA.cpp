// reset - starts new episodes
//
// The initial states of the N environments drawn from the interval enclosure of the options by the
// seeded CPU generator: uniform, a corner of the interval (symmetric: a fair coin per coordinate),
// the center, or the lower or upper corner. The step counter restarts at 1.
//
// Syntax:
//           obs = env.reset();
//
// Inputs:
//           env - the environment whose N copies of the plant start new episodes
//
// Outputs:
//           obs - the observations (N, n)
//
// See also: step, initial_set, cora/nn/rl/environment.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/reset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/environment.h"

#include "cora/global/error.h"

#include <cstdint>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The initial states (N, n) of the environments by the option of the initial set: drawn from the
/// seeded CPU generator, or a fixed point of the interval.
torch::Tensor aux_initial_states(const EnvOptions &options, int64_t n, torch::Generator &generator,
                                 const torch::TensorOptions &tensor_options) {
    const int64_t N = options.num_envs;
    const torch::Tensor inf = torch::tensor(options.x0_inf, tensor_options),
                        sup = torch::tensor(options.x0_sup, tensor_options);
    // the draws come from the seeded CPU generator
    const auto draw = [&] {
        return torch::rand({N, n}, generator, tensor_options.device(torch::kCPU))
            .to(tensor_options.device());
    };
    switch (options.initial) {
    case EnvOptions::Initial::uniform:
        return inf + (sup - inf) * draw();
    case EnvOptions::Initial::symmetric:
        // a corner of the interval, each coordinate by a fair coin (CORA's binornd)
        return torch::where(draw() < 0.5, inf.expand({N, n}), sup.expand({N, n}));
    case EnvOptions::Initial::center:
        return (0.5 * (inf + sup)).expand({N, n}).clone();
    case EnvOptions::Initial::inf:
        return inf.expand({N, n}).clone();
    case EnvOptions::Initial::sup:
        // every environment starts at the upper corner
        return sup.expand({N, n}).clone();
    }
    CORA_FAIL(Error::wrong_value, "CtrlEnvironment::reset: an unknown initial option");
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor CtrlEnvironment::reset() {
    // check inputs
    InputChecks checks;

    // 1. the initial states of the environments
    state_ = aux_initial_states(options_, plant_.dim(), generator_, tensor_options_);
    // 2. the first step
    step_number_ = 1;
    // 3. the observation
    return state_.clone();
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
