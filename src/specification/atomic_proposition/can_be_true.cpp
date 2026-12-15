// can_be_true - whether some state of a set can satisfy an atomic proposition
//
// True if the proposition can hold in loc and the projection of S onto its dimensions intersects
// its set, by the sets' is_intersecting at the default tolerance. A pair of classes without an
// intersection test is Error::noops.
//
// Syntax:
//           bool res = ap.can_be_true(S);
//           bool res = ap.can_be_true(S, loc);
//
// Inputs:
//           S - a set of states
//           loc - the location; optional, default: 0
//
// Outputs:
//           res - whether some state of S can satisfy the proposition
//
// See also: can_be_false, evaluate_point

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/atomicProposition.m:canBeTrue
// CORALean: Specification/AtomicProposition/Operations/CanBeTrue.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"

#include <cstdint>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

bool AtomicProposition::can_be_true(const sets::Set &S, int64_t loc) const {
    // check inputs
    InputChecks checks;

    // 1. in the location, and the projection meets the set
    return contains_loc(loc) && sets::is_intersecting(*set_, *S->project(dims_));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
