// rl_train_options_validate - the checks of the options of a training
//
// Raises Error::out_of_domain if the episodes or the print frequency are below 1, or the
// visualization rate or the early stop is negative.
//
// Syntax:
//           rl_train_options_validate() - RlTrainOptions::validate, e.g.
//           options.validate();
//
// Inputs:
//           options - the RlTrainOptions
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
#include "cora/nn/rl/options/rl_train_options.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

void RlTrainOptions::validate() const {
    // 1. fail if an option is out of range
    if (!(episodes >= 1 && print_freq >= 1 && vis_rate >= 0 && early_stop >= 0)) {
        CORA_FAIL(Error::out_of_domain,
                  "RlTrainOptions: episodes >= 1, print_freq >= 1, vis_rate >= 0 "
                  "and early_stop >= 0");
    }
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
