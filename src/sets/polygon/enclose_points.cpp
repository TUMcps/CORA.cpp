// enclose_points - the polygon of a point cloud
//
// The convex hull of the points as a polygon of one piece (CORA takes the boundary of the
// alpha shape of shrink factor 0.5, a possibly non-convex region inside the hull); a conservative
// result: it holds every point. A cloud on a line or a point is a degenerate piece.
//
// Syntax:
//           Polygon pgon = Polygon::enclose_points(points);
//
// Inputs:
//           points - points (N, 2), one per row, N at least 1
//
// Outputs:
//           pgon - the polygon that holds all points
//
// Guarantee: outer
//
// See also: enclose_points, convex_hull, Polytope::enclose_points

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::enclose_points are wrong.
void aux_check_inputs(const Tensor &points) {
    if (!(points.defined() && points.ndim() == 2 && points.size(-1) == 2 && points.size(0) >= 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("the points must be (N, 2) with N at least 1, one per row"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polygon Polygon::enclose_points(const Tensor &points) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points);
    }

    // 1. the hull of the points
    const Polytope hull = Polytope::enclose_points(points);
    // 2. as one piece
    return Polygon(std::vector<Polytope>{hull});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
