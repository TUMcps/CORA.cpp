// is_bounded - whether a set is bounded
//
// A zonotope, a capsule, an ellipsoid, a constrained zonotope, a bundle, a polynomial zonotope, a
// polygon and the empty set are always bounded; an interval is unless a bound is infinite; a
// polytope is if its support function is finite along enough directions; the whole space is bounded
// only in R^0. Error::noops for a class without it. For a batch, every member must be bounded.
//
// Syntax:
//           res = S.is_bounded();
//
// Inputs:
//           S - a set
//
// Outputs:
//           res - true if the set lies in a ball
//
// See also: is_full_dim, Interval::is_bounded, Zonotope::is_bounded

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "sets/cont_set/private/priv_noops.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool ContSet::is_bounded() const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return is_bounded_impl();
}

bool ContSet::is_bounded_impl() const { priv_noops("is_bounded", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
