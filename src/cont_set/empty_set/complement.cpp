// complement - the complement of the empty set, as CORA's emptySet.not
//
// Syntax:
//           Fullspace F = E.complement();
//
// Inputs:
//           -
//
// Outputs:
//           F - the whole space of the dimension of E. CORA calls it `not`, a keyword of C++
//
// See also: Fullspace::complement

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   04-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/not.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Fullspace EmptySet::complement() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return Fullspace(n_);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
