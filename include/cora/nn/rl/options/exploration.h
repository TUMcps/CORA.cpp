// exploration - the exploration noise of an agent
//
// The noise of the actions of the exploration: Gaussian, or Ornstein-Uhlenbeck (theta 0.15, step
// 0.01). Its factor decays by decay per episode: exponentially in (0, 1], linearly (|decay|) below
// 0.
//
// Syntax:
//           Exploration e{.type = Exploration::Type::gaussian, .scale = 0.1};
//
// Options:
//           type - gaussian or ou; default: ou
//           scale - the scale of the noise; default: 0.2
//           decay - the factor of the decay per episode; default: 1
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

namespace cora::nn::rl {
/// The exploration noise: Gaussian, or Ornstein-Uhlenbeck (theta 0.15, step 0.01); its
/// factor decays by `decay` per episode: exponentially in (0, 1], linearly (|decay|) below 0.
struct Exploration {
    /// The kind of the noise.
    enum class Type {
        /// Gaussian noise.
        gaussian,
        /// Ornstein-Uhlenbeck noise.
        ou,
    };
    /// The kind of the noise.
    Type type = Type::ou;
    /// The scale of the noise.
    double scale = 0.2;
    /// The factor by which the noise decays per episode.
    double decay = 1.0;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
