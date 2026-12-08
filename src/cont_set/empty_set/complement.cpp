// complement - the complement of the empty set
//
// The complement of the empty set is the whole space of the same dimension. The function is called
// complement because `not` is a keyword of C++.
//
// Syntax:
//           F = E.complement();
//
// Inputs:
//           E - the empty set of dimension n
//
// Outputs:
//           F - the whole space R^n
//
// See also: Fullspace::complement

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/not.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Fullspace EmptySet::complement() const {
    // check inputs
    InputChecks checks;

    // 1. the whole space
    return Fullspace(n_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
