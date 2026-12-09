// cart_prod - the Cartesian product of two sets of any classes
//
// The product is not commutative: the table of binary_pairs() holds a pair only in the order of its
// registration, the class of lower precedence first, so a pair in the other order (an interval and
// a zonotope) raises Error::noops. The sets may differ in dimension. The product is exact for
// intervals, zonotopes, polytopes, constrained zonotopes and bundles; for two ellipsoids it is an
// enclosure (Ellipsoid::cart_prod).
//
//           S = {(x, y) | x in S1, y in S2}
//
// Syntax:
//           S = cart_prod(S1, S2);
//
// Inputs:
//           S1 - a set of dimension n1
//           S2 - a set of dimension n2
//
// Outputs:
//           S - the product of dimension n1 + n2, in the class of S1
//
// See also: registry, plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/cartProd.m
// CORA: contSet/@contSet/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set cart_prod(const ContSet &S1, const ContSet &S2) {
    // 1. dispatch to the classes of the sets
    return detail::dispatch(BinaryOp::cart_prod, S1, S2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
