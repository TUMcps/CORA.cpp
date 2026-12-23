// priv_check_finite - refuses a set whose numbers are not finite, before a test on it answers
//
// A comparison with NaN is false, so a containment or an intersection test on a set with a NaN
// answers something that says nothing about the set. A NaN anywhere in the data of the set is
// Error::reach_set_explosion, and so is an infinite entry of a set of centers and generators. The
// infinite bounds of an interval and the infinite offsets of a polytope are meant, and pass. A
// class without numbers of its own (EmptySet, Fullspace, LevelSet) and a class defined outside
// the library pass as well.
//
// Syntax:
//           priv_check_finite(S);
//           bool ok = priv_all_finite(t);
//
// Inputs:
//           S - a set of any class
//           t - a tensor
//
// Outputs:
//           ok - whether every entry of t is finite
//
// See also: Specification::check, AtomicProposition::can_be_true, priv_location_reach

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's checks answer on a set with NaN

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"

namespace cora::sets {

/// Whether every entry of t is finite (priv_entries_finite: no allocation on the CPU).
bool priv_all_finite(const Tensor &t);

/// Raises Error::reach_set_explosion if a test on the set S would have no answer.
void priv_check_finite(const ContSet &S);

/// The same for the set of a step of a discrete-time system, whose time step cannot be lowered.
void priv_check_finite_discrete(const ContSet &S);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
