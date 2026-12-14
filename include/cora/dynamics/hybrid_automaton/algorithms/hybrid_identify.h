// hybrid_identify - the "clustering" algorithm of HybridAutomaton::identify
//
// The points are clustered by the affine models of windows around them (k-means [2], then each
// point to the best-fitting cluster model), one location per cluster, and an exit surface per
// observed switch or jump gives an invariant and a guard [1]. Choose it to learn a hybrid automaton
// from a trajectory of unknown mode.
//
// Syntax:
//           HybridAutomaton::identify(trajectories, alg::HybridIdentify{.max_locations = 5});
//
// Options:
//           max_locations - the most clusters tried; >= 1; default: 10
//           threshold - the least relative gain of one more cluster; in [0, 1]; default: 0.1
//           jump_factor - a step this many times the median step (scaled) is a jump; > 1; default:
//             10
//           window - the points of a local model; 0: 2 (n + 1 + m) + 1; >= 0; default: 0
//           replicates - the k-means replicates; >= 1; default: 10
//           seed - the seed of k-means; default: 0
//
// See also: hybrid_automaton.h, dmd.h
//
// References:
//    [1] N. Kochdumper et al. "Robust identification of hybrid automata from noisy data", HSCC
//        2025.
//    [2] D. Arthur, S. Vassilvitskii. "k-means++: the advantages of careful seeding", SODA 2007,
//        pp. 1027-1035.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/identify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The identification of a hybrid automaton [7]: the points clustered by the affine models of
/// windows around them (k-means [8], then each point to the best-fitting cluster model), one
/// location per cluster, and an exit surface per observed switch or jump as invariant and guard.
struct HybridIdentify {
    int max_locations = 10;  ///< the most clusters tried
    double threshold = 0.1;  ///< the least relative gain of one more cluster
    double jump_factor = 10; ///< a step this many times the median step (scaled) is a jump
    int window = 0;          ///< the points of a local model; 0: 2 (n + 1 + m) + 1
    int replicates = 10;     ///< the k-means replicates
    int seed = 0;            ///< the seed of k-means

    /// The name of the algorithm, "clustering".
    static constexpr const char *name = "clustering";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "HybridIdentify";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::HybridIdentify";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("max_locations", &HybridIdentify::max_locations, options::at_least(1)),
            field("threshold", &HybridIdentify::threshold, options::range(0.0, 1.0)),
            field("jump_factor", &HybridIdentify::jump_factor,
                  options::at_least(1.0).but({.min_open = true})),
            field("window", &HybridIdentify::window, options::at_least(0)),
            field("replicates", &HybridIdentify::replicates, options::at_least(1)),
            field("seed", &HybridIdentify::seed));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
