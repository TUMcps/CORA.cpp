// box - the smallest box around the whole space, as CORA's fullspace.box
//
// Syntax:
//           Fullspace B = F.box();
//
// Inputs:
//           -
//
// Outputs:
//           B - the set itself: the whole space is its own box (interval() has its bounds)
//
// See also: interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/box.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::box() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return *this;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
