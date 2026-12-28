// pancake - the guard intersection "pancake" of HybridAutomaton::reach
//
// The flow is slowed down by the distance to the guard, so that the set flattens in front of it
// like a pancake; one step of the original flow then takes it across, and the set over that step is
// projected onto the guard. No set is intersected. Choose it for a guard that is a hyperplane
// crossed by all runs, and for sets that are long in the direction of the flow.
//
// Syntax:
//           alg::HybridStandard{.guard_intersect = alg::Pancake{.steps = 200}}
//
// Options:
//           steps - the most steps of the slowed flow, of time_step each; >= 1; default: 100
//           taylor_terms - the order of the Taylor series of the slowed flow; default: 10
//           zonotope_order - the order its sets are reduced to; default: 50
//           tensor_order - 2 or 3: the order of its linearization errors; default: 3
//           error_order - tensor_order 3: the order of the set the Hessian maps; default: 5
//           intermediate_order - tensor_order 3: the order of the error set; default: 50
//
// See also: hybrid_automaton.h, guard_intersect.h
//
// References:
//    [1] S. Bak, S. Bogomolov, M. Althoff. "Time-triggered conversion of guards for reachability
//        analysis of hybrid automata", FORMATS 2017.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect_pancake.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// The guard intersection "pancake": the sets flattened in front of the guard, then one step.
struct Pancake {
    int steps = 100;             ///< the most steps of the slowed flow
    int taylor_terms = 10;       ///< the order of its Taylor series
    int zonotope_order = 50;     ///< the order its sets are reduced to
    int tensor_order = 3;        ///< the order of its linearization errors, 2 or 3
    int error_order = 5;         ///< tensor_order 3: the order of the set the Hessian maps
    int intermediate_order = 50; ///< tensor_order 3: the order of the error set

    /// The name of the algorithm, "pancake".
    static constexpr const char *name = "pancake";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Pancake";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Pancake";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("steps", &Pancake::steps, options::at_least(1)),
            field("taylor_terms", &Pancake::taylor_terms, options::taylor_terms),
            field("zonotope_order", &Pancake::zonotope_order, options::zonotope_order),
            field("tensor_order", &Pancake::tensor_order, options::tensor_order),
            field("error_order", &Pancake::error_order, options::at_least(1)),
            field("intermediate_order", &Pancake::intermediate_order, options::at_least(1)));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
