// split_into_convex_sets - the convex pieces of a polygon
//
// The stored pieces: each is convex and their union is the polygon. A polygon built from a boundary
// has the pieces that the boundary was cut into (ear clipping, merged greedily).
//
// Syntax:
//           pieces = pgon.split_into_convex_sets();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           pieces - the convex pieces as vertex polytopes (k, 2)
//
// See also: pieces, triangulation

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/splitIntoConvexSets.m
// CORALean: ContSet/Polygon/Float/Operations/SplitIntoConvexSets.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/settings.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<Polytope> Polygon::split_into_convex_sets() const {
    // check inputs
    InputChecks checks;

    // 1. the pieces
    return pieces_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
