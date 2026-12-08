// intersect_impl - the intersection of two sets by the table of classes, without a check
//
// Looks up the pair of classes in the table and calls its function; the dimensions are not checked
// (intersect does that). Error::noops for a pair that is not in the table.
//
// Syntax:
//           S = detail::intersect_impl(S1, S2);
//
// Inputs:
//           S1 - a set of dimension n, not checked
//           S2 - a set of dimension n, not checked
//
// Outputs:
//           S - what the function of the pair returns, as intersect
//
// See also: intersect, registry

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

namespace detail {


Set intersect_impl(const ContSet &S1, const ContSet &S2) {
    // 1. dispatch to the classes of the sets
    return lookup(BinaryOp::intersect, S1, S2);
}

} // namespace detail
} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
