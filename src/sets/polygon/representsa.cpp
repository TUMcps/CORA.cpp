// representsa - whether a polygon is also a set of another class
//
// Decided by the vertices of the pieces. The empty polygon is neither a point nor the origin. Any
// other type raises Error::not_supported.
//
// Syntax:
//           b = pgon.representsa(type);
//           b = pgon.representsa(type, tol);
//
// Inputs:
//           pgon - a polygon
//           type - the class to compare with:
//             "emptySet"   no piece has a vertex
//             "point"      a vertex, and all vertices agree with the first
//             "origin"     a vertex, and all vertices are 0
//             "polygon"    always
//             "fullspace"  never
//           tol - how far the coordinates of a vertex may be off; optional, default 0
//
// Outputs:
//           b - whether the polygon is of that class
//
// See also: empty

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       25-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polygon/representsa_.m
// CORALean: ContSet/Polygon/Float/Operations/RepresentsaEmptySet.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/polygon/private/priv.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// Whether the polygon has a vertex and every vertex is at most tol from the first one, or from
/// the origin, per coordinate.
bool aux_is_point(const Polygon &P, bool origin, double tol) {
    const std::vector<Piece> pieces = priv_hosts(P);
    const Point *first = nullptr;
    for (const Piece &piece : pieces) {
        for (const Point &v : piece) {
            first = first == nullptr ? &v : first;
            const Point p = origin ? Point{0.0, 0.0} : *first;
            if (!(std::abs(v[0] - p[0]) <= tol && std::abs(v[1] - p[1]) <= tol)) {
                return false;
            }
        }
    }
    return first != nullptr;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the tolerance is negative or the type is not one that a polygon answers.
void aux_check_inputs(const std::string &type, const Tol &tol, const Tensor &like) {
    check_tol(tol, like.dtype());
    if (!(type == "emptySet" || type == "point" || type == "origin" || type == "polygon" ||
          type == "fullspace")) {
        CORA_FAIL(Error::not_supported, "a polygon answers 'emptySet', 'point', 'origin', "
                                        "'polygon' and 'fullspace' only, got '" +
                                            type + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Polygon::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol_arg, like_);
    }

    // 1. a polygon is one, and is bounded
    if (type == "polygon" || type == "fullspace") {
        return type == "polygon";
    }
    // 2. empty: no piece has a vertex
    if (type == "emptySet") {
        return std::all_of(pieces_.begin(), pieces_.end(),
                           [](const Polytope &P) { return P.V().size(0) == 0; });
    }
    // 3. a point: exact unless the caller gives a tolerance
    const Tol given = tol_arg || current_tolerance() ? tol_arg : Tol(0.0);
    return aux_is_point(*this, type == "origin", resolve_tol(given, like_.dtype()));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
