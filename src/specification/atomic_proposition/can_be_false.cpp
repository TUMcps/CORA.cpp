// can_be_false - whether some state of a set can violate an atomic proposition
//
// True if the proposition cannot hold in loc or the projection of S onto its dimensions is not
// contained in its set, by the sets' contains at the default tolerance. A pair of classes without
// a containment test is Error::noops.
//
// Syntax:
//           bool res = ap.can_be_false(S);
//           bool res = ap.can_be_false(S, loc);
//
// Inputs:
//           S - a set of states
//           loc - the location; optional, default: 0
//
// Outputs:
//           res - whether some state of S can violate the proposition
//
// See also: can_be_true, evaluate_point

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/atomicProposition.m:canBeFalse
// CORALean: Specification/AtomicProposition/Operations/CanBeFalse.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"

#include <cstdint>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

bool AtomicProposition::can_be_false(const sets::Set &S, int64_t loc) const {
    // check inputs
    InputChecks checks;

    // 1. outside the location, or the projection leaves the set
    return !contains_loc(loc) || !sets::contains(*set_, *S->project(dims_));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
