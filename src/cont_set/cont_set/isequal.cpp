// isequal - whether two sets are the same, as CORA's contSet.isequal
//
// A class relaxes its own parts: the bounds of a box, the center and generators of a zonotope.
//
// Syntax:
//           res = isequal(S1, S2);
//           res = isequal(S1, S2, tol);
//
// Inputs:
//           S1, S2 - sets of one dimension
//           tol - what the class relaxes; default: the repository tolerance
//
// Outputs:
//           res - true if the two sets are equal; the class of lower CORA precedence decides
//
// See also: registry, eq, ne

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool isequal(const ContSet &S1, const ContSet &S2, Tol tol) {
    // 1. dispatch to the classes of the sets
    return detail::dispatch(BinaryOp::isequal, S1, S2, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
