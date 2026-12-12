// td3_options_validate - the checks of the options of a TD3 agent
//
// Those of AgentOptions, then Error::out_of_domain if the noise or the clip of the target is
// negative or the policy delay is below 1.
//
// Syntax:
//           td3_options_validate() - Td3Options::validate, e.g.
//           options.validate();
//
// Inputs:
//           options - the Td3Options
//
// Outputs:
//           -
//
// See also: agent_options_validate, cora/nn/rl/options.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/error.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/td3_options.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

// TD3's own options
void Td3Options::validate() const {
    // 1. validate the shared options
    AgentOptions::validate();
    // 2. fail if a TD3 option is out of range
    if (!(target_noise >= 0 && target_clip >= 0 && policy_delay >= 1)) {
        CORA_FAIL(Error::out_of_domain,
                  "Td3Options: target_noise, target_clip >= 0 and policy_delay >= 1");
    }
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
