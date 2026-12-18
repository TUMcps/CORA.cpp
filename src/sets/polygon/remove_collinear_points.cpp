// remove_collinear_points - a polygon without the collinear vertices of its pieces
//
// A vertex of a piece is dropped if the cross product of its two edges is at most tol times the
// product of their lengths (sine of the turning angle), so with tol 0 only exactly collinear ones
// go; the polygon is unchanged. A piece keeps at least its vertices if fewer than three would
// remain.
//
// Syntax:
//           Polygon R = pgon.remove_collinear_points();
//           Polygon R = pgon.remove_collinear_points(tol);
//
// Inputs:
//           pgon - a polygon
//           tol - bound of the sine of the turning angle of a vertex that is dropped; optional,
//             default 0
//
// Outputs:
//           R - the same region with the collinear vertices of every piece removed
//
// Guarantee: exact
//
// See also: compact, vertices

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polygon/removeCollinearPoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/settings.h"
#include "cora/sets/polygon/polygon.h"
#include "sets/polygon/private/priv.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Pieces ------------------------------------------------------------------------------------------

/// Whether the vertex b between a and c turns by an angle of sine at most tol.
bool aux_is_collinear(const Point &a, const Point &b, const Point &c, double tol) {
    const double cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
    const double lengths =
        std::hypot(b[0] - a[0], b[1] - a[1]) * std::hypot(c[0] - b[0], c[1] - b[1]);
    return std::abs(cross) <= tol * lengths;
}

/// The vertices of the piece without the collinear ones; the piece if fewer than three remain.
Piece aux_without_collinear(const Piece &v, double tol) {
    const std::size_t k = v.size();
    Piece kept;
    for (std::size_t i = 0; i < k; ++i) {
        if (!aux_is_collinear(v[(i + k - 1) % k], v[i], v[(i + 1) % k], tol)) {
            kept.push_back(v[i]);
        }
    }
    return kept.size() >= 3 ? kept : v;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::remove_collinear_points are wrong.
void aux_check_inputs(double tol) {
    if (!(tol >= 0.0)) {
        CORA_FAIL(Error::wrong_value, "tol must be nonnegative, got " + std::to_string(tol));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polygon Polygon::remove_collinear_points(double tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol);
    }

    // 1. the pieces on the host
    std::vector<Piece> pieces = priv_hosts(*this);
    // 2. the collinear vertices of every piece removed
    for (Piece &v : pieces) {
        v = aux_without_collinear(v, tol);
    }
    // 3. the polygon
    return priv_polygon_of(pieces, like_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
