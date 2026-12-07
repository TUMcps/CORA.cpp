// enclose_points - the smallest box around points, as CORA's interval.enclosePoints
//
// Syntax:
//           Interval I = Interval::enclose_points(points);
//
// Inputs:
//           points - the points as columns, (..., n, N) with N >= 1
//
// Outputs:
//           I - [min, max] over the columns, per row; nothing rounds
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

    // 1. the box of the points
    return {points.min(-2), points.max(-2)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
