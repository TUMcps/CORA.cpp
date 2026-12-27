// hyperplane_map - the guard intersection "hyperplane_map" of HybridAutomaton::reach
//
// The start points of the crossing are mapped onto the guard: with a constant flow for every start
// point, the point where a run meets the hyperplane is a function of its start, whose image is
// enclosed; what the flow changes meanwhile is added as an error. No set is intersected. Choose it
// for a guard that is a hyperplane crossed by all runs at once, with a flow that is not close to
// parallel to it, and for a small time_step.
//
// Syntax:
//           alg::HybridStandard{.guard_intersect = alg::HyperplaneMap{.guard_order = 10}}
//
// Options:
//           guard_order - the order of the start set in the quadratic part; >= 1; default: 5
//           taylor_terms - the order of the flow over the crossing; >= 1; default: 10
//           zonotope_order - the order the result is reduced to; default: 50
//
// See also: hybrid_automaton.h, guard_intersect.h
//
// References:
//    [1] M. Althoff, B. Krogh. "Avoiding geometric intersection operations in reachability
//        analysis of hybrid systems", HSCC 2012.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect_hyperplaneMap.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// The guard intersection "hyperplane_map": the start set of the crossing mapped onto the guard.
struct HyperplaneMap {
    int guard_order = 5;     ///< the order of the start set in the quadratic part
    int taylor_terms = 10;   ///< the order of the flow over the crossing
    int zonotope_order = 50; ///< the order the result is reduced to

    /// The name of the algorithm, "hyperplane_map".
    static constexpr const char *name = "hyperplane_map";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "HyperplaneMap";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::HyperplaneMap";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("guard_order", &HyperplaneMap::guard_order, options::at_least(1)),
            field("taylor_terms", &HyperplaneMap::taylor_terms, options::taylor_terms),
            field("zonotope_order", &HyperplaneMap::zonotope_order, options::zonotope_order));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
