// is_convex - whether a polygon is one convex piece
//
// True for no piece, and for a polygon in which one piece holds every other piece: then the region
// is that piece. A convex union of several pieces, none of which holds the others, gives false:
// false does not say that the region is not convex.
//
// Syntax:
//           b = pgon.is_convex();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           b - whether some piece holds every piece
//
// See also: isequal, split_into_convex_sets

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/isConvex.m
// CORALean: ContSet/Polygon/Float/Operations/IsConvex.lean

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
