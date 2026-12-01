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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/radius.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

double EmptySet::ball_radius() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return 0.0;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
