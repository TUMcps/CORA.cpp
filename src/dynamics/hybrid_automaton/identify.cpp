// identify - a hybrid automaton fit to measured trajectories
//
// The trajectories are resampled at a uniform time step; jumps are the steps far longer than the
// median step. The points are clustered by the affine models fit to windows around them (k-means of
// the models, then each point to the cluster model that fits its derivative best), with as many
// clusters as improve the error of the simulated runs by more than alg.threshold [1]. Each cluster
// becomes a location with its affine flow. Every observed switch or jump out of a location gives an
// exit surface, a hyperplane through its crossing points, that bounds the invariant of that
// location and is the guard of the transition; a jump gets the affine reset fit to it, a switch the
// identity.
//
// With alg.surfaces = "decision_tree" the state space is divided by a tree of hyperplanes instead
// [1, Sec. 3.2], its leaves the locations (private/priv_identify_tree.cpp).
//
// Raises Error::wrong_value if the trajectories have no states or fewer than three time points, or
// an option is out of range.
//
// Syntax:
//           HA = HybridAutomaton::identify(trajectories);
//           HA = HybridAutomaton::identify(trajectories, alg);
//           HA = HybridAutomaton::identify(trajectories, custom);
//           HA = HybridAutomaton::identify(trajectories, name);
//           HA = HybridAutomaton::identify(trajectories, name, options);
//
// Inputs:
//           trajectories - the measured runs: states x (M, S, K, n) and inputs u (M, K, m)
//           alg - alg::HybridIdentify (default): reads max_locations, threshold, jump_factor,
//             window, replicates and seed; optional
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           HA - the identified automaton, one location per cluster
//
// See also: simulate, best_initial_location
//
// References:
//    [1] N. Kochdumper et al. "Robust identification of hybrid automata from noisy data", HSCC
//        2025.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       30-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/identify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_identify.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/settings.h"
#include "dynamics/hybrid_automaton/private/priv.h"

#include "cora/global/error.h"

#include <string>
#include <type_traits>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of HybridAutomaton::identify are wrong.
template <class Alg>
void aux_check_inputs(const Trajectory &trajectories, const Alg &alg) {
    validate_options(alg);
    if constexpr (std::is_same_v<Alg, alg::HybridIdentify>) {
        if (!(alg.surfaces == "exits" || alg.surfaces == "decision_tree")) {
            CORA_FAIL(Error::wrong_value,
                      "surfaces must be 'exits' or 'decision_tree', got '" + alg.surfaces + "'");
        }
    }
    if (!(trajectories.x().has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("the trajectories need the states x"));
    }
    if (!(trajectories.num_steps() >= 3)) {
        CORA_FAIL(Error::wrong_value, std::string("the trajectories need three time points"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

HybridAutomaton HybridAutomaton::identify(const Trajectory &trajectories,
                                          const alg::HybridIdentify &alg) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectories, alg);
    }

    // 1. the data: the points and the jumps
    const HybridData data = priv_hybrid_data(trajectories, alg.jump_factor);
    // 2. the clusters of the local models
    const HybridClusters clusters = priv_hybrid_clusters(data, alg);
    // 3. the automaton of the clusters
    return alg.surfaces == "decision_tree" ? priv_hybrid_tree_automaton(data, clusters, alg)
                                           : priv_hybrid_automaton(data, clusters);
}


// An algorithm of one's own -----------------------------------------------------------------------

HybridAutomaton
HybridAutomaton::identify(const Trajectory &trajectories,
                          const alg::Algorithm<HybridAutomaton(const Trajectory &)> &alg) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectories, alg);
    }

    // 1. the fit, computed by the algorithm of the user
    return alg.run(trajectories);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
