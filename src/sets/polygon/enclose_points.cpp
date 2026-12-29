// enclose_points - the polygon of a point cloud
//
// The convex hull of the points as a polygon of one piece (CORA takes the boundary of the
// alpha shape of shrink factor 0.5, a possibly non-convex region inside the hull); a conservative
// result: it holds every point. A cloud on a line or a point is a degenerate piece. While the
// programs are checked (linprog_checked), the hull grows by the rounding that puts a point outside.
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
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/polygon/private/priv.h"

#include <cstddef>
#include <cstdint>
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

/// Whether the hull of the vertices V (N, 2) is proved to hold every point.
bool aux_holds(const Tensor &V, const std::vector<double> &points) {
    const Piece corners = priv_host(Polytope(V));
    for (std::size_t k = 0; k < points.size(); k += 2) {
        if (!priv_piece_holds(corners, {points[k], points[k + 1]})) {
            return false;
        }
    }
    return true;
}

/// The hull of the vertices V (N, 2), grown about their mean until every point is proved to lie in
/// it; one without area as it is.
Polytope aux_checked(const Tensor &V, const Tensor &points) {
    if (V.size(0) < 3) {
        return Polytope(V);
    }
    const std::vector<double> x = points.data();
    const Tensor mean = V.mean(0, true);
    for (const double growth : {0.0, 0x1p-46, 0x1p-40, 0x1p-30, 0x1p-20, 0x1p-10}) {
        const Tensor W = growth > 0 ? V + (V - mean) * growth : V;
        if (aux_holds(W, x)) {
            return Polytope(W);
        }
    }
    CORA_FAIL(Error::solver_issue, "the polygon is not proved to hold the points");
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
    // 2. as one piece; checked: it holds every point
    return Polygon(std::vector<Polytope>{linprog_checked() ? aux_checked(hull.V(), points) : hull});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
