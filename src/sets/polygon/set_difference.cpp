// set_difference - the difference of two polygons
//
// The pieces of the polygon are made disjoint, then each is cut by every piece of S that overlaps
// it: a step leaves one convex part per edge of the subtracted hull (priv_minus_piece). Parts that
// share an edge and have a convex union are joined, parts thinner than 1e-9 dropped (priv_merge).
// The parts are disjoint and convex; the result is the closure of the difference.
//
// Syntax:
//           R = pgon.set_difference(S);
//
// Inputs:
//           pgon - a polygon
//           S - a polygon
//
// Outputs:
//           R - the points of pgon that are not inside S
//
// See also: intersect, priv_minus_piece

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/subtract.m
// CORA: contSet/@polygon/mldivide.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/polygon/polygon.h"
#include "sets/polygon/private/priv.h"

#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polygon Polygon::set_difference(const Polygon &S) const {
    // check inputs
    InputChecks checks;

    // 1. the pieces to remove
    std::vector<Piece> subtrahends;
    // 2. their hulls
    for (const Piece &q : priv_hosts(S)) {
        subtrahends.push_back(priv_hull(q));
    }
    // 3. the parts
    std::vector<Piece> parts;
    // 4. the disjoint parts of this polygon, each cut by every piece of S
    for (const Piece &p : priv_disjoint(priv_hosts(*this))) {
        std::vector<Piece> mine = {p};
        // cut by every piece of S
        for (const Piece &q : subtrahends) {
            std::vector<Piece> next;
            for (const Piece &m : mine) {
                for (Piece &d : priv_minus_piece(m, q)) {
                    next.push_back(std::move(d));
                }
            }
            mine = std::move(next);
        }
        parts.insert(parts.end(), mine.begin(), mine.end());
    }
    // 5. the polygon
    return priv_polygon_of(priv_merge(parts), like_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
