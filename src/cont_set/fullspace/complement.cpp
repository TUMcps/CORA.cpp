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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   04-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/not.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

EmptySet Fullspace::complement() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return EmptySet(n_);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
