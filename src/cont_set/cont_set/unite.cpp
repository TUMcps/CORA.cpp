// unite - the union of two sets, enclosed, as CORA's contSet.or
//
// Syntax:
//           S = unite(S1, S2);
//           S = Set(S1) | Set(S2);
//
// Inputs:
//           S1, S2 - sets of one dimension
//
// Outputs:
//           S - a set that contains S1 ∪ S2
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
