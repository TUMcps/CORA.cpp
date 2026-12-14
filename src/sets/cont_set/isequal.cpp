// isequal - whether two sets are the same set
//
// The function of the pair of classes decides, found in the table of binary_pairs(); a pair that is
// not in it raises Error::noops. A class relaxes its own parts by tol: the bounds of an interval,
// the center and generators of a zonotope (up to order and sign), the rows of a polytope, the shape
// matrix and center of an ellipsoid. Where the data differ, a polytope, a constrained zonotope and
// a bundle are compared by mutual containment. Sets of different dimension are not equal. Of a
// batch, every member must be.
//
// Syntax:
//           res = isequal(S1, S2);
//           res = isequal(S1, S2, tol);
//
// Inputs:
//           S1 - a set of dimension n
//           S2 - a set of dimension n
//           tol - what the class of the pair relaxes, nonnegative; optional, default: the
//             repository tolerance
//
// Outputs:
//           res - true if the two sets are equal up to tol
//
// See also: registry, eq, ne

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/registry.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool isequal(const ContSet &S1, const ContSet &S2, Tol tol) {
    // 1. dispatch to the classes of the sets
    return detail::dispatch(BinaryOp::isequal, S1, S2, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
