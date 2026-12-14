// is_intersecting_impl - whether two sets meet, by the table of classes, without a check
//
// Looks up the pair of classes in the table and calls its function; the dimensions and tol are not
// checked (is_intersecting does that). Error::noops for a pair that is not in the table.
//
// Syntax:
//           res = detail::is_intersecting_impl(S1, S2, tol);
//
// Inputs:
//           S1 - a set of dimension n, not checked
//           S2 - a set of dimension n, not checked
//           tol - as in is_intersecting, not checked
//
// Outputs:
//           res - what the function of the pair answers, as is_intersecting
//
// See also: is_intersecting, registry

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/registry.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

namespace detail {


bool is_intersecting_impl(const ContSet &S1, const ContSet &S2, Tol tol) {
    // 1. dispatch to the classes of the sets
    return lookup(BinaryOp::is_intersecting, S1, S2, tol);
}

} // namespace detail
} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
