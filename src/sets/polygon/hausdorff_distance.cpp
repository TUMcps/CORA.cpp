// hausdorff_distance - the Hausdorff distance of a polygon to a polygon or points
//
// The largest distance of a vertex of one set to the other (the distance of a point to a polygon is
// 0 inside, else the least distance to a piece), as the vertices decide the distance of two
// polygons whose pieces are convex. An empty polygon has the distance 0 to the empty set and Inf to
// another.
//
// Syntax:
//           d = pgon.hausdorff_distance(S);
//           d = pgon.hausdorff_distance(points);
//
// Inputs:
//           pgon - a polygon
//           S - a polygon
//           points - points (N, 2), one per row
//
// Outputs:
//           d - the Hausdorff distance
//
// Guarantee: exact
//
// See also: Polytope::hausdorff_distance, Polygon::contains

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/hausdorffDist.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Distances ---------------------------------------------------------------------------------------

/// The distance of the point x (2) to the polygon: 0 inside, else the least over the pieces.
double aux_distance_to_point(const Polygon &pgon, const Tensor &x) {
    if (pgon.contains(x).all()) {
        return 0.0;
    }
    double least = std::numeric_limits<double>::infinity();
    for (const Polytope &P : pgon.pieces()) {
        least = std::min(least, P.distance(x).item());
    }
    return least;
}

/// The largest distance of the points (N, 2) to the polygon; a row of NaN only is no point, it
/// separates two regions in a polygon's vertices.
double aux_farthest(const Polygon &pgon, const Tensor &points) {
    double farthest = 0.0;
    for (int64_t i = 0; i < points.size(0); ++i) {
        const Tensor x = points.slice(0, i, i + 1).reshape({2});
        if (x.isnan().min().item() == 0.0) {
            farthest = std::max(farthest, aux_distance_to_point(pgon, x));
        }
    }
    return farthest;
}

/// The result for an empty polygon: 0 against nothing, else Inf.
double aux_empty_distance(bool other_is_empty) {
    return other_is_empty ? 0.0 : std::numeric_limits<double>::infinity();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::hausdorff_distance are wrong.
void aux_check_inputs(const Tensor &points) {
    if (!(points.defined() && points.ndim() == 2 && points.size(-1) == 2)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("the points must be (N, 2), one per row"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Polygon::hausdorff_distance(const Tensor &points) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points);
    }

    // 1. an empty polygon
    if (pieces_.empty()) {
        return aux_empty_distance(points.size(0) == 0);
    }
    // 2. the farthest point
    return aux_farthest(*this, points);
}

double Polygon::hausdorff_distance(const Polygon &S) const {
    // check inputs
    InputChecks checks;

    // 1. an empty polygon
    if (pieces_.empty() || S.pieces_.empty()) {
        return aux_empty_distance(pieces_.empty() && S.pieces_.empty());
    }
    // 2. the vertices of each to the other
    return std::max(aux_farthest(S, vertices()), aux_farthest(*this, S.vertices()));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
