// contains_impl - the containment of two sets by the table of classes, without a check
//
// Looks up the pair of classes in the table and calls its function; the dimensions and tol are not
// checked (contains does that). The tolerance is passed on as given. Error::noops for a pair that
// is not in the table.
//
// Syntax:
//           res = detail::contains_impl(S1, S2, tol);
//
// Inputs:
//           S1 - the containing set
//           S2 - the set that may lie inside
//           tol - as in contains, not checked
//
// Outputs:
//           res - what the function of the pair answers, as contains
//
// See also: contains, registry

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/registry.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

namespace detail {


bool contains_impl(const ContSet &S1, const ContSet &S2, Tol tol) {
    // 1. dispatch to the classes of the sets
    return lookup(BinaryOp::contains, S1, S2, tol);
}

} // namespace detail
} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
