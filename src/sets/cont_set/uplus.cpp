// uplus - the set itself
//
// By default the set is translated by the vector of n entries -0, which changes no number (x + (-0)
// = x); an interval returns itself.
//
//           R = +S = S
//
// Syntax:
//           R = S.uplus();
//
// Inputs:
//           S - a set of dimension n
//
// Outputs:
//           R - the same set, in the class of S, with every number as it was
//
// See also: uminus, minus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/uplus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set ContSet::uplus() const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return uplus_impl();
}

Set ContSet::uplus_impl() const {
    // 1. the class operation
    return translate_impl(center_impl().full_like({dim_impl()}, -0.0));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
