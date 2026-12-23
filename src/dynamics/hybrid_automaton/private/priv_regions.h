// priv_regions - the lift and the intersection of invariants and guards
//
// The invariants and guards of the components of a parallel hybrid automaton are lifted to the
// joint state and intersected: two polytopes stay a polytope, a level set with anything becomes a
// level set (the rows of a polytope as linear equations).
//
// Syntax:
//           R = priv_region_lift(R, N, state_bind);
//           R = priv_region_intersect(R1, R2);
//           full = priv_region_is_fullspace(R);
//
// See also: region.h, ParallelHybridAutomaton::merge_invariants, Transition::synchronize

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the declarations of the region helpers of the parallel hybrid automaton.
// CORA.cpp: coracpp/hybridAutomaton/regions

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/region.h"

#include <cstdint>
#include <vector>

namespace cora::dynamics {

/// The region of n states in N states, coordinate j at state_bind[j]; the other states are free.
Region priv_region_lift(const Region &R, int64_t N, const std::vector<int64_t> &state_bind);

/// The intersection of two regions of one dimension: a polytope of two polytopes, else a level set.
Region priv_region_intersect(const Region &R1, const Region &R2);

/// Whether the region is the whole space: a polytope without constraints.
bool priv_region_is_fullspace(const Region &R);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
