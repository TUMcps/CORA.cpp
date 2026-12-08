// is_bounded - whether a set is bounded, as CORA's contSet.isBounded
//
// Syntax:
//           res = S.is_bounded();
//
// Inputs:
//           S - set
//
// Outputs:
//           res - true if the set lies in a ball; for a batch, if every member does
//
// See also: is_full_dim, Interval::is_bounded, Zonotope::is_bounded

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/settings.h"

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
