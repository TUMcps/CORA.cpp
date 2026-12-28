// is_intersecting - whether two oriented rectangles meet
//
// They meet unless their corners are separated on one of the four edge directions.
//
// Syntax:
//           bool meet = body.is_intersecting(other);
//
// Inputs:
//           body - a rectangle of width, height, orientation and center
//           other - the second rectangle
//
// Outputs:
//           meet - whether the closed rectangles meet
//
// See also: cora/dynamics/road/occupancy.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/intersection/Rectangle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "dynamics/road/private/priv.h"

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

bool Rectangle::is_intersecting(const Rectangle &other) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rectangle(*this);
        priv_check_rectangle(other);
    }

    // 1. the extents of both on the edge directions of both
    const Axes axes = priv_axes(orientation, other.orientation);
    return priv_meet(priv_extent(priv_corners(*this), axes),
                     priv_extent(priv_corners(other), axes));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
