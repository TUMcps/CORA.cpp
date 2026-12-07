// ball_radius - the radius of the ball around the center that holds a capsule (CORA's radius)
//
// The generator's length plus the radius; 0 for the empty capsule (CORA's is empty).
//
// Syntax:
//           r = C.ball_radius();
//
// Inputs:
//           -
//
// Outputs:
//           r - |g|_2 + r, (...)
//
// See also: volume, Interval::ball_radius

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/radius.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Capsule::ball_radius() const {
    // check inputs
    InputChecks checks;

    // 1. radius of the ball around the center: longest reach from it
    return priv_norm(gc()).add(rc()).squeeze(-1).squeeze(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
