// rot2d - points turned by an angle about the origin
//
// Syntax:
//           Tensor q = rot2d(theta, points);
//
// Inputs:
//           theta - the angle in radians
//           points - the points as columns (2, K)
//
// Outputs:
//           q - the turned points (2, K)
//
// See also: cora/dynamics/road/occupancy.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/intersection/rot2d.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless the points have two rows.
void aux_check_inputs(const Tensor &points) {
    if (!(points.ndim() == 2 && points.size(0) == 2)) {
        CORA_FAIL(Error::dimension_mismatch, "the points must be (2, K)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor rot2d(double theta, const Tensor &points) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points);
    }

    // 1. the rotation matrix times the points
    const double c = std::cos(theta), s = std::sin(theta);
    return Tensor::like(points, {c, -s, s, c}, {2, 2}).matmul(points);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
