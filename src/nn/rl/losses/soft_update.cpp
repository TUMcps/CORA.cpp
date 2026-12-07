// soft_update - the target network follows the network
//
// target <- tau source + (1 - tau) target, parameter by parameter, without a graph.
//
// Syntax:
//           soft_update(target, source, tau);
//
// Inputs:
//           target - the target's module
//           source - the network's module
//           tau - the step
//
// Outputs:
//           target - moved towards the source
//
// See also: td_target, cora/nn/rl/losses.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA updates the target's weights in place in trainNetworkStep

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/train/module.h"

#include "cora/global/error.h"

#include <cstddef>
#include <string>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of soft_update are wrong.
void aux_check_inputs(const NeuralNetworkModule &target, const NeuralNetworkModule &source,
                      double tau) {
    if (!(target->parameters().size() == source->parameters().size() && tau >= 0 && tau <= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("soft_update: the networks have the same "
                                                  "parameters and tau lies in [0, 1]"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void soft_update(NeuralNetworkModule &target, const NeuralNetworkModule &source, double tau) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(target, source, tau);
    }

    // 1. no gradient for the update
    torch::NoGradGuard no_grad;
    // 2. the parameters of both networks
    const auto t = target->parameters(), s = source->parameters();
    // 3. move the target towards the source
    for (std::size_t k = 0; k < t.size(); ++k) {
        t[k].mul_(1.0 - tau).add_(s[k] * tau);
    }
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
