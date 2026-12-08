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

#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"

#include <string>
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

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("max_locations", &HybridIdentify::max_locations),
                               field("threshold", &HybridIdentify::threshold),
                               field("jump_factor", &HybridIdentify::jump_factor),
                               field("window", &HybridIdentify::window),
                               field("replicates", &HybridIdentify::replicates),
                               field("seed", &HybridIdentify::seed));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of HybridIdentify is out of its range.
inline void check_hybrid_identify(const HybridIdentify &o) {
    // the counts, then the threshold and the factor of the jumps
    if (!(o.max_locations >= 1 && o.replicates >= 1 && o.window >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("HybridIdentify: max_locations and replicates must be >= 1, "
                              "window >= 0"));
    }
    if (!(o.threshold >= 0 && o.threshold <= 1 && o.jump_factor > 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("HybridIdentify: need 0 <= threshold <= 1 and jump_factor > 1"));
    }
}

/// Refuses invalid values of the options.
inline void HybridIdentify::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_hybrid_identify(*this);
    }
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
