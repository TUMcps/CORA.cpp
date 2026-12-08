// is_intersecting - whether two polygons meet
//
// False only if every pair of pieces is strictly separated along the normal (d1, -d0) of the
// difference d of two vertices of either piece, by comparing the bounds of the support of both
// pieces along it. All edges are among these differences, so convex pieces that do not meet are
// always separated; touching pieces meet. Only tol = 0 is available (Error::not_supported
// otherwise).
//
// Syntax:
//           b = pgon.is_intersecting(S);
//           b = pgon.is_intersecting(S, tol);
//
// Inputs:
//           pgon - a polygon
//           S - a polygon
//           tol - only 0 is available; optional, default: unset
//
// Outputs:
//           b - whether the polygons share a point
//
// See also: contains, intersect

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polygon/isIntersecting_.m
// CORALean: ContSet/Polygon/Float/Operations/IsDisjoint.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The normals of the vertex differences of the piece, vertex l before m.
std::vector<Point> aux_normals(const Piece &r) {
    std::vector<Point> out;
    for (const Point &a : r) {
        for (const Point &b : r) {
            out.push_back({a[1] - b[1], b[0] - a[0]});
        }
    }
    return out;
}

/// Whether some normal keeps p strictly below q.
bool aux_separated(const Piece &p, const Piece &q) {
    std::vector<Point> normals = aux_normals(p);
    const std::vector<Point> more = aux_normals(q);
    normals.insert(normals.end(), more.begin(), more.end());
    for (const Point &d : normals) {
        if (priv_bound_dot(p, d) < -priv_bound_dot(q, {-d[0], -d[1]})) {
            return true;
        }
    }
    return false;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::is_intersecting are wrong.
void aux_check_inputs(const Tol &tol) {
    if (!(!tol || *tol == 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("is_intersecting: only tol = 0 is supported, as in CORALean"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Polygon::is_intersecting(const Polygon &S, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol);
    }

    // 1. the pieces of both
    const std::vector<Piece> A = priv_hosts(*this), B = priv_hosts(S);
    // 2. a pair that meets
    for (const Piece &p : A) {
        for (const Piece &q : B) {
            if (!aux_separated(p, q)) {
                return true;
            }
        }
    }
    // 3. none
    return false;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
