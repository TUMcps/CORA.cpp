// guard_intersect - the variant of the guard intersections of HybridStandard
//
// The methods that intersect a guard with the reachable sets of a location: ZonoGirard (the
// default), NondetGuard, ConZonotopeGuard, PolytopeGuard, HyperplaneMap, Pancake, and OwnGuard for
// a method of one's own.
//
// See also: hybrid_standard.h
//
// References: none (a variant of the algorithms, not a method)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the choice of guardIntersect, as a variant

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hyperplane_map.h"
#include "cora/dynamics/hybrid_automaton/algorithms/nondet_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/own_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/pancake.h"
#include "cora/dynamics/hybrid_automaton/algorithms/polytope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"

#include <variant>

namespace cora::dynamics::alg {
/// The guard intersection methods.
using GuardIntersect = std::variant<ZonoGirard, NondetGuard, ConZonotopeGuard, PolytopeGuard,
                                    HyperplaneMap, Pancake, OwnGuard>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
