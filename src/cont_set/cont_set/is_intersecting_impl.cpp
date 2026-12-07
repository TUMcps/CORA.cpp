// is_intersecting_impl - whether two sets intersect, unchecked, as CORA's isIntersecting_
//
// Error::noops without a pair.
//
// Syntax:
//           res = detail::is_intersecting_impl(S1, S2, tol);
//
// Inputs:
//           S1, S2 - sets of one dimension
//           tol - as is_intersecting (not checked)
//
// Outputs:
//           res - what the table has for the classes, as is_intersecting
//
// See also: is_intersecting, registry

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/global/tensor/tolerance.h"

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
