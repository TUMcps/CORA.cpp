// convex_hull - a set that contains the convex hull of two sets
//
// The hull is exact where the class has it: polytopes, constrained zonotopes, the empty set (the
// hull is the other set) and the whole space (the hull is the whole space). An interval gives the
// tightest interval enclosure of both, a zonotope the enclosure of the two (coarser than the hull),
// a capsule and an ellipsoid an enclosing capsule or ellipsoid. A pair that is not in the table of
// binary_pairs() raises Error::noops, sets of different dimension Error::dimension_mismatch.
//
//           S contains conv(S1 u S2)
//
// Syntax:
//           S = convex_hull(S1, S2);
//
// Inputs:
//           S1 - a set of dimension n
//           S2 - a set of dimension n
//
// Outputs:
//           S - the hull or an enclosure of it, in the class the pair returns
//
// See also: registry, unite

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/convHull.m
// CORA: contSet/@contSet/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set convex_hull(const ContSet &S1, const ContSet &S2) {
    // 1. dispatch to the classes of the sets
    return detail::dispatch(BinaryOp::convex_hull, S1, S2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
