// unite - a set that contains the union of two sets
//
// The function of the pair of classes decides, found in the table of binary_pairs(); a pair that is
// not in it raises Error::noops, sets of different dimension Error::dimension_mismatch. An interval
// gives the tightest interval enclosure of both, a zonotope an enclosing zonotope, a polytope the
// convex hull, a constrained zonotope an enclosing constrained zonotope without constraints and a
// bundle the enclosure through its constrained zonotope; a polygon is exact (the pieces of both).
// Two proper ellipsoids need a solver (Error::not_supported).
//
//           S contains S1 u S2
//
// Syntax:
//           S = unite(S1, S2);
//           S = Set(S1) | Set(S2);
//
// Inputs:
//           S1 - a set of dimension n
//           S2 - a set of dimension n
//
// Outputs:
//           S - the union or an enclosure of it, in the class the pair returns
//
// See also: registry, intersect, convex_hull

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set unite(const ContSet &S1, const ContSet &S2) {
    // 1. dispatch to the classes of the sets
    return detail::dispatch(BinaryOp::unite, S1, S2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
