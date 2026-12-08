// contains_impl - whether a set contains another one with no check, as CORA's contSet.contains_
//
// Syntax:
//           res = detail::contains_impl(S1, S2, tol);
//
// Inputs:
//           S1, S2 - sets of one dimension
//           tol - as contains (not checked)
//
// Outputs:
//           res - what the table has for the classes, as contains; Error::noops without a pair
//
// See also: contains, registry

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/global/tensor/tolerance.h"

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
