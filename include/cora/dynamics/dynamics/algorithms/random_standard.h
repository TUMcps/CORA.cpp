// random_standard - the "standard" sampling of simulate_random: corners, inside, piecewise inputs
//
// The trajectories of simulate_random from start points of the initial set and inputs of the input
// set: the first ceil(frac_vert * N) start points are extreme points of the set, the others drawn
// inside it; the first frac_inp_vert * N trajectories take extreme inputs, the others inputs
// inside the set. The input is piecewise constant, nr_const_inp pieces of equal length over the
// horizon, one draw per piece. The system's own simulation algorithm (alg::Exact of a LinearSys,
// alg::RungeKutta4 of a NonlinearSys) runs each piece, sampled every time_step.
//
// Syntax:
//           sys.simulate_random(problem, alg::RandomStandard{.frac_vert = 0.5}, 20, rng);
//
// Options:
//           time_step - the sampling step; 0 or positive and finite; default: 0, every step
//           frac_vert - the fraction of start points that are extreme points, in [0, 1];
//             default: 0.5
//           frac_inp_vert - the fraction of trajectories with extreme inputs, in [0, 1];
//             default: 0.5
//           nr_const_inp - the number of constant input pieces, at least 1; default: 1
//
// See also: random_gaussian.h, random_rrt.h, linear_sys.h, nonlinear_sys.h
//
// References: none (sampling of corners and inner points)

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_simulateStandard.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <cstdint>
#include <tuple>

namespace cora::dynamics::alg {
/// The trajectories from extreme and inner start points and piecewise-constant inputs.
struct RandomStandard {
    double time_step = 0;       ///< the sampling step; 0: every integration step
    double frac_vert = 0.5;     ///< the fraction of start points that are extreme points
    double frac_inp_vert = 0.5; ///< the fraction of trajectories whose inputs are extreme points
    int64_t nr_const_inp = 1;   ///< the number of constant pieces of the input

    /// The name of the algorithm, "standard".
    static constexpr const char *name = "standard";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "RandomStandard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::RandomStandard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &RandomStandard::time_step, options::sampling_step),
            field("frac_vert", &RandomStandard::frac_vert,
                  options::range(0, 1).but(
                      {.doc = "the fraction of start points that are extreme points of the set",
                       .example = "0.5"})),
            field("frac_inp_vert", &RandomStandard::frac_inp_vert,
                  options::range(0, 1).but(
                      {.doc = "the fraction of trajectories whose inputs are extreme points",
                       .example = "0.5"})),
            field("nr_const_inp", &RandomStandard::nr_const_inp,
                  options::at_least(1).but(
                      {.doc = "the number of constant pieces of the input", .example = "4"})));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
