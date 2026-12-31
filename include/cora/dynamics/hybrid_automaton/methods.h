// methods - the methods of the operations of a hybrid automaton chosen by name
//
// One table per operation (cora/global/methods.h): the operation calls the method of the given name
// from it, and an own method is added to it.
//
// Syntax:
//           methods::hybrid_automaton_reach_guard_intersect().add(name, f);
//
// Inputs:
//           name - the name of the method: letters, digits, '_', '-' and '.'
//           f - the method, with the arguments of the table or the first of them
//
// See also: cora/global/methods.h, algorithms/own_guard.h, cora::help("register")

// Authors:       Claude Opus 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/global/methods.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <optional>
#include <vector>

namespace cora::dynamics {
struct HyperplaneCrossing;

/// What a guard intersection may need besides the sets and the guard.
struct GuardCrossing {
    /// The location that the sets leave.
    const Location &location;
    /// The input as a set of the state space, B U + c.
    const sets::Zonotope &input;
    /// The method with its options, for those of the library.
    const alg::GuardIntersect &method;
    /// The set before the crossing, for the methods of the library that map it; else null.
    const HyperplaneCrossing *start;
    /// Whether the intervals of the enclosures are dense, for those of the library.
    bool dense;
};

namespace methods {

/// The guard intersections of reach and verify: a set that holds every state of the sets, the
/// neighbouring ones that meet the guard, that lies in the guard, a polytope; empty if there is
/// none. The dimension of an own result is checked, not that it holds the states.
Methods<std::optional<sets::Set>(const std::vector<sets::Set> &sets, const sets::Polytope &guard,
                                 const GuardCrossing &crossing)> &
hybrid_automaton_reach_guard_intersect();

} // namespace methods
} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
