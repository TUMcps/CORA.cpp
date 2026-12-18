// random_rrt - the "rrt" sampling of simulate_random: a rapidly-exploring random tree
//
// The trajectories of simulate_random that explore the reachable set: the system's reachable set
// is computed with its default reach algorithm at reach_step; at each of its steps, every one of
// the N trajectories draws a target in the time-point set enlarged by stretch_fac, continues the
// tree node closest to it (distances scaled by the radii of the set's box), runs one step with
// each vertex of the input set and keeps the end closest to the target. The trajectories are
// sampled at the steps of the reachable set.
//
// Syntax:
//           sys.simulate_random(problem, alg::RandomRrt{.reach_step = 0.1}, 20, rng);
//
// Options:
//           reach_step - the step of the reachable set and of the tree, positive and finite
//             (required)
//           vert_samp - whether start points and targets are extreme points; default: true
//           stretch_fac - the factor that enlarges the time-point sets, at least 1; default: 1
//
// See also: random_standard.h, random_gaussian.h, linear_sys.h, nonlinear_sys.h
//
// References: none (a rapidly-exploring random tree over the reachable set)

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_simulateRRT.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The trajectories of a rapidly-exploring random tree in the reachable set.
struct RandomRrt {
    double reach_step = 0;    ///< the step of the reachable set and of the tree, required
    bool vert_samp = true;    ///< whether start points and targets are extreme points
    double stretch_fac = 1.0; ///< the factor that enlarges the time-point sets

    /// The name of the algorithm, "rrt".
    static constexpr const char *name = "rrt";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "RandomRrt";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::RandomRrt";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("reach_step", &RandomRrt::reach_step,
                  options::time_step.but(
                      {.doc = "the step of the reachable set and of the tree", .example = "0.1"})),
            field("vert_samp", &RandomRrt::vert_samp,
                  cora::option::Option{
                      .doc = "whether start points and targets are extreme points of the sets"}),
            field("stretch_fac", &RandomRrt::stretch_fac,
                  options::at_least(1).but({.doc = "the factor that enlarges the time-point sets",
                                            .finite = true,
                                            .example = "1.1"})));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
