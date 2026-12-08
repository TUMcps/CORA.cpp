// ball_radius - the radius of the smallest ball around the empty set, as CORA's emptySet.radius
//
// Syntax:
//           double r = E.ball_radius();
//
// Inputs:
//           -
//
// Outputs:
//           r - 0, the supremum of the norms over no point
//
// See also: volume, Interval::ball_radius

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/radius.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

double EmptySet::ball_radius() const {
    // check inputs
    InputChecks checks;

    // 1. no ball
    return 0.0;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
