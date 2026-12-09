// enclose_points - the tightest interval enclosure of points
//
// The bounds are the minimum and the maximum of each coordinate over the N points.
//
// Syntax:
//           I = Interval::enclose_points(points);
//
// Inputs:
//           points - the points, one per row (batch..., N, n) with N >= 1 (otherwise
//             Error::wrong_value)
//
// Outputs:
//           I - the interval with the smallest and the largest coordinates, bounds (batch..., n)
//
// See also: convex_hull

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::enclose_points are wrong.
void aux_check_inputs(const Tensor &points) {
    if (!(points.ndim() >= 2 && points.size(-2) >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "enclose_points: give at least one point, as rows (..., N, n), got the shape " +
                      shape_text(points.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::enclose_points(const Tensor &points) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points);
    }

    // 1. the interval enclosure of the points
    return {points.min(-2), points.max(-2)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
