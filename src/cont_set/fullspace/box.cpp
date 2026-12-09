// box - the smallest box around the whole space
//
// The whole space is its own box: the result is the set itself, and interval() gives the same set
// as the interval (-Inf, Inf)^n.
//
// Syntax:
//           B = F.box();
//
// Inputs:
//           F - the whole space of dimension n
//
// Outputs:
//           B - the whole space F
//
// See also: interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/box.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::box() const {
    // check inputs
    InputChecks checks;

    // 1. itself
    return *this;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
