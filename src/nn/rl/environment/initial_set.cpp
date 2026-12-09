// initial_set - the set of the initial states
//
// The interval of the initial states as a zonotope (uniform and symmetric draws), or the point of
// its center, lower or upper corner (a zonotope without generators). It is the start of the
// set-valued episodes of the evaluation.
//
// Syntax:
//           Zonotope X0 = env.initial_set(initial);
//
// Inputs:
//           initial - how the episode starts
//
// Outputs:
//           X0 - the initial set
//
// See also: reset, step_set, cora/nn/rl/environment.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/reset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/environment.h"
#include "nn/rl/environment/private/priv_backend.h"

#include "cora/global/backend/torch.h"

#include <cstdint>


using namespace cora::sets;

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

Zonotope CtrlEnvironment::initial_set(EnvOptions::Initial initial) const {
    // check inputs
    InputChecks checks;

    // 1. the dimension of the plant
    const int64_t n = plant_.dim();
    // 2. the bounds on the device
    const torch::Tensor inf = torch::tensor(options_.x0_inf, tensor_options_),
                        sup = torch::tensor(options_.x0_sup, tensor_options_);
    // 3. the backend of the device
    const BackendScope scope(priv_backend(tensor_options_.device()));
    // 4. the interval enclosure of the options
    if (initial == EnvOptions::Initial::uniform || initial == EnvOptions::Initial::symmetric) {
        return Zonotope(from_torch(0.5 * (inf + sup)), from_torch(torch::diag(0.5 * (sup - inf))));
    }
    // 5. a point: a zonotope without generators
    const torch::Tensor c = initial == EnvOptions::Initial::inf   ? inf
                            : initial == EnvOptions::Initial::sup ? sup
                                                                  : 0.5 * (inf + sup);
    // 6. the point set
    return Zonotope(from_torch(c), from_torch(torch::zeros({0, n}, tensor_options_)));
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
