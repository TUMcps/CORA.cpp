// convex_hull - the convex hull of two sets, enclosed, as CORA's contSet.convHull
//
// Syntax:
//           S = convex_hull(S1, S2);
//
// Inputs:
//           S1, S2 - sets of one dimension
//
// Outputs:
//           S - a set that contains the convex hull of S1 ∪ S2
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
