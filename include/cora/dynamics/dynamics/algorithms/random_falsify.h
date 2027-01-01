// random_falsify - the algorithm "falsify" of simulate_random
//
// Extreme trajectories by optimization: for directions d of the outputs, falsify searches the
// initial state and the piecewise-constant input that take d' y farthest. Half of the runs look at
// all times, half at the final time. The directions are +- the axes of `dims`, then random unit
// vectors in them.
//
// Syntax:
//           Trajectory traj = sys.simulate_random(problem, alg::RandomFalsify{}, 10);
//
// Options:
//           time_step - the sampling step of the runs; 0: t_final / (10 nr_const_inp); default: 0
//           nr_const_inp - the number of constant pieces of the input; default: 10
//           dims - the outputs that the directions span, 0-based; empty: all
//
// See also: random_standard.h, falsify.h

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_simulateFalsify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <cstdint>
#include <tuple>
#include <vector>

namespace cora::dynamics::alg {
/// The trajectories that take the outputs farthest in given directions.
struct RandomFalsify {
    double time_step = 0;        ///< the sampling step; 0: t_final / (10 nr_const_inp)
    int64_t nr_const_inp = 10;   ///< the number of constant pieces of the input
    std::vector<int64_t> dims{}; ///< the outputs of the directions; empty: all

    /// The name of the algorithm, "falsify".
    static constexpr const char *name = "falsify";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "RandomFalsify";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::RandomFalsify";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &RandomFalsify::time_step, options::sampling_step),
            field("nr_const_inp", &RandomFalsify::nr_const_inp,
                  options::at_least(1).but(
                      {.doc = "the number of constant pieces of the input", .example = "10"})),
            field("dims", &RandomFalsify::dims));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
