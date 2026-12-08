// volume_loss - the logarithmic volume of generators, as a loss
//
// The mean over the batch of the sum over the outputs of log(2 r), r the sum of the absolute
// generators of that output; an output with r = 0 (a point) adds 0 and has gradient 0. Raises
// Error::dimension_mismatch unless G is (B, q, k) with B >= 1.
//
//           v = 1 / B sum_b sum_k log(2 r_bk),  r_bk = sum_q |G_bqk|
//
// Syntax:
//           v = volume_loss(G);
//
// Inputs:
//           G - generators (B, q, k)
//
// Outputs:
//           v - the loss, a scalar with the graph of G
//
// See also: critic_loss, actor_loss, cora/nn/rl/losses.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA computes the size term in place in the trainings of the actor and the critic

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/losses.h"

#include "cora/global/error.h"

#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of volume_loss are wrong.
void aux_check_inputs(const torch::Tensor &G) {
    if (!(G.dim() == 3 && G.size(0) >= 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("volume_loss: the generators are (B, q, k) with B >= 1"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor volume_loss(const torch::Tensor &G) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G);
    }

    // 1. r (B, k): the radius; log(2 r) above 1e-30, else (a point set) 0 and no gradient
    const torch::Tensor r = G.abs().sum(1);
    // 2. the radii of positive size
    const torch::Tensor positive = r > 1e-30; // NOLINT(tolerance): the radius of a point set
    // 3. the radii, one where there is none
    const torch::Tensor safe = torch::where(positive, r, torch::ones_like(r));
    // 4. the mean log volume
    return (torch::log(2.0 * safe) * positive.to(r.scalar_type())).sum() / double(G.size(0));
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
