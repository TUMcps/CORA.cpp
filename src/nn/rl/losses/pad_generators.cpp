// pad_generators - generators zero-padded to a number of rows
//
// The generators G (B, q, k) cut or zero-padded to q_total rows (CORA's zeros of
// num_init_gens), so that the generators of two sets line up.
//
// Syntax:
//           G = pad_generators(G, q_total);
//
// Inputs:
//           G - generators (B, q, k)
//           q_total - the rows wanted
//
// Outputs:
//           G - generators (B, q_total, k)
//
// See also: noise_generators, cora/nn/rl/losses.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA pads the generators in place in the trainings

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/losses.h"

#include "cora/global/error.h"

#include <cstdint>
#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of pad_generators are wrong.
void aux_check_inputs(const torch::Tensor &G, int64_t q_total) {
    if (!(G.dim() == 3 && q_total >= 0)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("pad_generators: the generators are (B, q, k) and q_total >= 0"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

torch::Tensor pad_generators(const torch::Tensor &G, int64_t q_total) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G, q_total);
    }

    // 1. too many generators: cut
    if (G.size(1) >= q_total) {
        return G.slice(1, 0, q_total);
    }
    // 2. too few: pad with zeros
    return torch::cat({G, torch::zeros({G.size(0), q_total - G.size(1), G.size(2)}, G.options())},
                      1);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
