// exact_noise - the options of LinProbSys::simulate
//
// The states at the sampling times have the exact law: every step adds a sample of the covariance
// that the noise has over the step, so that a larger step loses no accuracy.
//
// Syntax:
//           sys.simulate(problem, alg::ExactNoise{.time_step = 0.01}, rng);
//
// Options:
//           time_step - the sampling step; positive, or 0 for a hundredth of t_final; default: 0
//
// See also: lin_prob_sys.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/simulate.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// The simulation of a linear system with white noise by the exact law of its steps.
struct ExactNoise {
    double time_step = 0; ///< the sampling step; 0: a hundredth of t_final

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "ExactNoise";
    /// How a call writes the options, as the examples of the messages show it.
    static constexpr const char *call = "alg::ExactNoise";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &ExactNoise::time_step, options::sampling_step));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
