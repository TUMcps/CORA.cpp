// priv_sound_region - a guard or an invariant of the proven hybrid reach over polynomial zonotopes
//
// A region is a polytope or a level set. A set certainly misses a polytope where a row lies beyond
// its zonotope, and a level set where the range of a constraint over the box of that zonotope
// excludes it, or no point of the box satisfies an equality. The part of a crossing in a polytope
// is the cut of priv_sound_cut in the first basis; in a level set it is the box of the sets, cut to
// the equalities, then the first equality solved on it.
//
// Syntax:
//           bool away = priv_region_misses(region, S);
//           std::optional<PolyZonotope> R = priv_region_cut(region, sets, method);
//
// Inputs:
//           region - the guard or the invariant
//           S - a set
//           sets - the sets of a crossing
//           method - the guard intersection with its options
//
// Outputs:
//           away - whether no state of S is in the region
//           R - the enclosure of the states of the sets in the region, none if there is none
//
// See also: priv_sound_cut, priv_sound_poly

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps and guard intersections have no bound of the rounding errors
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/GuardRegionMissFloat.lean
// CORALean: HybridDynamics/Operations/GuardRegionCutFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

/// Why the region is not covered (a level set whose constraints have no expression tree, or are
/// no equality or inequality); empty if it is.
std::string priv_region_refused(const Region &region);

/// Whether test holds for Z or, up to the depth, for both halves of Z along its longest generator:
/// for a test of the box that proves a property of all points.
bool priv_all_pieces(const sets::Zonotope &Z, int depth,
                     const std::function<bool(const sets::Zonotope &)> &test);

/// Whether the set is certainly outside of the region; for a level set, its zonotope is split up
/// to the depth.
bool priv_region_misses(const Region &region, const sets::PolyZonotope &S, int depth = 0);

/// The part of the union of the sets (at least one) in the region, none if certainly empty.
std::optional<sets::PolyZonotope> priv_region_cut(const Region &region,
                                                  const std::vector<sets::PolyZonotope> &sets,
                                                  const alg::GuardIntersect &method);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
