// td3_options - TD3, the agent with two critics and a smoothed target, on top of DDPG's options
//
// The options of TD3 [1]: two critics, the smaller target, and the smoothing noise of the target.
// The actor is updated at every step (policy_delay 1). The noise is added to the next observation,
// or to the target action as Fujimoto et al., clipped to +-target_clip.
//
// Syntax:
//           Td3Options o{.target_noise = 0.1};
//
// Options:
//           target_noise - the scale of the noise of the target; default: 0.2
//           target_noise_on - observation or action; default: observation
//           target_clip - the bound of the noise of the target; default: 0.5
//           policy_delay - the critic updates per actor update; default: 1
//           and the options of AgentOptions
//
// See also: agent_options.h, ddpg_options.h
//
// References:
//    [1] S. Fujimoto, H. van Hoof, D. Meger. "Addressing function approximation error in
//        actor-critic methods", ICML 2018.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/options/agent_options.h"

#include <cstdint>

namespace cora::nn::rl {
/// Where TD3's target smoothing noise acts: on the next observation (the default),
/// or on the target action, as Fujimoto et al. (clipped to
/// +-target_clip).
enum class TargetNoise {
    /// The noise is added to the observation.
    observation,
    /// The noise is added to the action.
    action,
};

/// TD3 (Fujimoto et al.): two critics, the smaller target. The actor is updated at every step
/// (policy_delay 1).
struct Td3Options : AgentOptions {
    /// The scale of the noise of the target.
    double target_noise = 0.2;
    /// Where the noise of the target is added.
    TargetNoise target_noise_on = TargetNoise::observation;
    /// The bound of the noise of the target.
    double target_clip = 0.5;
    /// The number of critic updates per actor update.
    int64_t policy_delay = 1;

    /// Refuses invalid values of the options.
    void validate() const;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
