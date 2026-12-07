// split_into_convex_sets - the convex pieces of a polygon, as CORA's splitIntoConvexSets
//
// The stored pieces (CORALean's Polygon.splitIntoConvexSets): convex, and their union is the
// polygon. CORA merges the triangles of its polyshape greedily, which the boundary
// constructor does too.
//
// Syntax:
//           std::vector<Polytope> pieces = pgon.split_into_convex_sets();
//
// Inputs:
//           -
//
// Outputs:
//           pieces - vertex polytopes (k, 2)
//
// See also: pieces, triangulation

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/splitIntoConvexSets.m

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
