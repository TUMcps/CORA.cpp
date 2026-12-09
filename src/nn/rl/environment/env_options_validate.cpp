// env_options_validate - the checks of the options of an environment
//
// Raises Error::dimension_mismatch if the interval enclosure of the initial states does not have n
// entries, Error::wrong_value if a lower bound exceeds its upper bound, and Error::out_of_domain
// unless the control step dt and the sampling time_step are positive with time_step <= dt, max_step
// is positive, and max_steps and num_envs are at least 1.
//
// Syntax:
//           env_options_validate() - EnvOptions::validate, e.g.
//           options.validate(n);
//
// Inputs:
//           options - the EnvOptions
//           n - the number of states of the plant
//
// Outputs:
//           -
//
// See also: env_options_defaults, cora/nn/rl/environment.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the typed options of the environment; CORA checks its options in validateRLoptions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/environment.h"

#include "cora/global/error.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

// the checks of the options
void EnvOptions::validate(int64_t n) const {
    // 1. fail if the initial interval has the wrong size
    if (int64_t(x0_inf.size()) != n || int64_t(x0_sup.size()) != n) {
        CORA_FAIL(Error::dimension_mismatch,
                  "EnvOptions: x0_inf and x0_sup have " + std::to_string(n) + " entries");
    }
    // 2. fail if a bound is reversed
    for (int64_t i = 0; i < n; ++i) {
        if (!(x0_inf[size_t(i)] <= x0_sup[size_t(i)])) {
            CORA_FAIL(Error::wrong_value, "EnvOptions: x0_inf must not exceed x0_sup");
        }
    }
    // 3. fail if the time or step options are out of range
    if (!(dt > 0 && time_step > 0 && time_step <= dt && max_step > 0 && max_steps >= 1 &&
          num_envs >= 1)) {
        CORA_FAIL(Error::out_of_domain, "EnvOptions: dt > 0, 0 < time_step <= dt, max_step > 0, "
                                        "max_steps >= 1 and num_envs >= 1");
    }
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
