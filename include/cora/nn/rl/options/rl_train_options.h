// rl_train_options - the options of the loop over episodes
//
// The loop of an agent's training on an environment: the number of episodes, how often it prints,
// which trajectories are stored, and the reward at which it stops.
//
// Syntax:
//           RlTrainOptions train{.episodes = 500};
//
// Options:
//           episodes - the number of episodes; default: 2000
//           print_freq - the episodes between prints; default: 50
//           vis_rate - store the trajectory of every vis_rate-th episode; 0: none; default: 0
//           early_stop - the reward at which the training stops; default: inf
//
// See also: agent_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <limits>

namespace cora::nn::rl {
/// The loop of an agent's training on an environment.
struct RlTrainOptions {
    /// The number of episodes.
    int64_t episodes = 2000;
    /// The number of episodes between prints.
    int64_t print_freq = 50;
    int64_t vis_rate = 0; ///< store the trajectory of every vis_rate-th episode (0: none)

    /// The reward at which the training stops.
    double early_stop = std::numeric_limits<double>::infinity();

    /// Refuses invalid values of the options.
    void validate() const;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
