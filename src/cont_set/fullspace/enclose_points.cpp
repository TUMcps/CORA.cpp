// enclose_points - the smallest set of the class that contains points: the whole space
//
// The whole space of the dimension of the points contains them. Raises Error::wrong_value if the
// points are not given as rows (..., N, n).
//
// Syntax:
//           F = Fullspace::enclose_points(points);
//
// Inputs:
//           points - points (..., N, n)
//
// Outputs:
//           F - the whole space of dimension n
//
// See also: Interval::enclose_points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::enclose_points are wrong.
void aux_check_inputs(const Tensor &points) {
    if (!(points.ndim() >= 2)) {
        CORA_FAIL(Error::wrong_value,
                  "enclose_points: give the points as rows (..., N, n), got the shape " +
                      shape_text(points.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::enclose_points(const Tensor &points) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points);
    }

    // 1. the whole space
    return Fullspace(points.size(-1));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
