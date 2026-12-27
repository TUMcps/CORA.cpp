// lift - a polygon with its coordinates reordered
//
// A polygon is two-dimensional and bounded: lift and project_high_dim only take N = 2, where they
// reorder the two coordinates (project). CORA refuses a larger N, which would leave unbounded or
// flat coordinates that a polygon cannot hold.
//
// Syntax:
//           Set R = pgon.lift(N, proj);
//           Set R = pgon.project_high_dim(N, proj);
//
// Inputs:
//           pgon - a polygon
//           N - the new dimension, 2
//           proj - the coordinates, {0, 1} or {1, 0}
//
// Outputs:
//           R - the polygon with those coordinates
//
// Guarantee: exact
//
// See also: project

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/lift_.m
// CORA: contSet/@polygon/projectHighDim_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless the new space is the plane.
void aux_check_inputs(int64_t N) {
    if (!(N == 2)) {
        CORA_FAIL(Error::not_defined, "polygons are two-dimensional, got N = " + std::to_string(N));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set Polygon::lift_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. only the plane
    aux_check_inputs(N);
    // 2. the coordinates in the order of proj (in 2D a swap is its own inverse)
    return project_impl(proj);
}

Set Polygon::project_high_dim_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. the same as lift
    return lift_impl(N, proj);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
