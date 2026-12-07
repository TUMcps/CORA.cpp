// enclose_points - the polytope spanned by a cloud of points
//
// A point is extreme if it is no convex combination of the others (a linear program each); the
// result has the extreme points as vertices. Of equal points the first is kept. A degenerate cloud
// (flat, a segment, a point) works as well; the MATLAB implementation reduces the cloud by a QR
// factorization and takes the facets of its hull, which fails for a flat cloud that does not span
// the origin. Not a batch.
//
// Syntax:
//           P = Polytope::enclose_points(points);
//
// Inputs:
//           points - the points (N, n), one per row, finite unless n = 1
//
// Outputs:
//           P - the vertex polytope of the extreme points of the cloud, in their order
//
// See also: convex_hull, Interval::enclose_points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Victor Gassmann
// CORA: contSet/@polytope/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::enclose_points are wrong.
void aux_check_inputs(const Tensor &points) {
    if (!(points.defined() && points.ndim() == 2)) {
        CORA_FAIL(
            Error::wrong_value,
            "enclose_points: the points must be a matrix (N, n), one per row, got the shape " +
                (points.defined() ? shape_text(points.shape())
                                  : std::string("of an empty tensor")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::enclose_points(const Tensor &points) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points);
    }

    // 1. the points
    const Rows cloud = priv_host_points(points);
    // 2. a single point
    if (cloud.size() <= 1) {
        return Polytope(points);
    }
    // 3. the extreme points
    return Polytope(points.take(priv_extreme_points(cloud), -2));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
