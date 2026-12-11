// noise_generators - the generators of the noise ball of observations
//
// The noise's generators, or its radius times the identity, as the rows (q, n) of every one of
// `batch` zonotopes.
//
// Syntax:
//           G = noise_generators(noise, n, batch, options);
//
// Inputs:
//           noise - Noise
//           n - the dimension of the observations
//           batch - the number of zonotopes
//           options - dtype and device
//
// Outputs:
//           G - the generators (batch, q, n)
//
// See also: pad_generators, cora/nn/rl/losses.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA builds the generators of the noise in place in the trainings

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/noise.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cstdint>
#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of noise_generators are wrong.
void aux_check_inputs(const Noise &noise, int64_t n, int64_t batch) {
    if (!(n >= 1 && batch >= 1 &&
          (!noise.generators.defined() ||
           (noise.generators.shape().size() == 2 && noise.generators.shape()[0] == n)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("noise_generators: n, batch >= 1 and the generators of the noise "
                              "are (n, q)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor noise_generators(const Noise &noise, int64_t n, int64_t batch,
                               const torch::TensorOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(noise, n, batch);
    }

    // 1. the noise generators, one row each
    const torch::Tensor rows = noise.generators.defined()
                                   ? to_torch(noise.generators).t().to(options)
                                   : noise.radius * torch::eye(n, options);
    // 2. the same rows for every batch entry
    return rows.unsqueeze(0).expand({batch, rows.size(0), rows.size(1)}).contiguous();
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
