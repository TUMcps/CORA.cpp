// is_convex - whether a polygon is convex, as CORA's isConvex
//
// No piece, or one piece that holds every piece (CORALean's Polygon.isConvex): then the
// region is that piece. true means convex; a convex union of several pieces gives false.
//
// Syntax:
//           bool b = pgon.is_convex();
//
// Inputs:
//           -
//
// Outputs:
//           b - whether the polygon is one convex piece
//
// See also: isequal, split_into_convex_sets

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/isConvex.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/settings.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Polygon::is_convex() const {
    // check inputs
    InputChecks checks;

    // 1. the pieces
    const std::vector<Piece> hosts = priv_hosts(*this);
    // 2. no piece
    if (hosts.empty()) {
        return true;
    }
    // 3. a piece against the others
    for (const Piece &p : hosts) {
        bool all = true;
        for (const Piece &q : hosts) {
            all = all && priv_piece_subset(q, p);
        }
        if (all) {
            return true;
        }
    }
    // 4. not convex
    return false;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
