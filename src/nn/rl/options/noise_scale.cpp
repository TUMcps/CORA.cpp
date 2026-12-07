// noise_scale - the scale of a noise ball
//
// Its radius, or for generators CORA's mean over the rows of the sum of the absolute generators:
// the divisor of the size terms of the losses.
//
// Syntax:
//           noise_scale() - Noise::scale, e.g.
//           double s = noise.scale();
//
// Inputs:
//           noise - Noise
//
// Outputs:
//           s - the scale
//
// See also: cora/nn/rl/options.h, cora/nn/rl/losses.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA divides by the noise in place in the trainings

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/options.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

double Noise::scale() const {
    // 1. a radius without generators is the scale
    if (!generators.defined()) {
        return radius;
    }
    // 2. CORA's mean over the rows of the sum of the absolute generators
    return to_torch(generators).abs().sum(1).mean().item<double>();
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
