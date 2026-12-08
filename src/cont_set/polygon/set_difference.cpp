// set_difference - the difference of two polygons
//
// The pieces of the polygon are made disjoint, then each is cut by every piece of S in turn: a step
// leaves one convex part per edge of the subtracted hull (priv_minus_piece). The parts are disjoint
// and convex; the result is the closure of the difference.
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

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/settings.h"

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
    return priv_polygon_of(parts, like_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
