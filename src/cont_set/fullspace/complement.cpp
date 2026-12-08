// complement - the complement of the whole space, as CORA's fullspace.not
//
// Syntax:
//           EmptySet E = F.complement();
//
// Inputs:
//           -
//
// Outputs:
//           E - the empty set of the dimension of F. CORA calls it `not`, a keyword of C++
//
// See also: EmptySet::complement

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/not.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

EmptySet Fullspace::complement() const {
    // check inputs
    InputChecks checks;

    // 1. empty
    return EmptySet(n_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
