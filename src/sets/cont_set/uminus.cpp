// uminus - the negated set
//
// By default the set is mapped by -I (linear_map); an interval and a constrained zonotope negate
// their own data.
//
//           R = -S = {-x | x in S}
//
// Syntax:
//           R = S.uminus();
//
// Inputs:
//           S - a set of dimension n
//
// Outputs:
//           R - the negated set, in the class of S
//
// See also: uplus, times, linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/uminus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set ContSet::uminus() const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return uminus_impl();
}

Set ContSet::uminus_impl() const { return map_of_entries(-center_impl().eye_like(dim_impl())); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
