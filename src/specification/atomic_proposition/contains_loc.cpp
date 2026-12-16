// contains_loc - whether an atomic proposition can hold in a location
//
// True if the proposition has no locations (it holds in all) or loc is one of them.
//
// Syntax:
//           bool res = ap.contains_loc(loc);
//
// Inputs:
//           loc - a location
//
// Outputs:
//           res - whether the proposition can hold in loc
//
// Guarantee: exact
//
// See also: evaluate_point, can_be_true

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/atomicProposition.m:containsLoc
// CORALean: Specification/AtomicProposition/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/atomic_proposition.h"

#include <algorithm>
#include <cstdint>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

bool AtomicProposition::contains_loc(int64_t loc) const {
    // check inputs
    InputChecks checks;

    // 1. no locations: all; else loc among them
    return locs_.empty() || std::find(locs_.begin(), locs_.end(), loc) != locs_.end();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
